# src/models/clip_evaluator.py
import sys
sys.path.append('./src/utils/imagenet_utils')  # 确保可以找到imagenet_utils
import torch
import clip
import numpy as np
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

from src.utils.imagenet_utils import imagenet_classes

class CLIPEvaluator:
    def __init__(self, model_name='ViT-B/32', pretrained=False, device='cuda', ckpt_path=None, image_size=224, patch_size=16):
        """
        Args:
            model_name (str): CLIP支持的模型名称, e.g., 'ViT-B/32', 'RN50'.
            pretrained (bool): CLIP模型总是预训练的，这个参数不影响行为，但保留以保持接口一致性.
            device (str): PyTorch设备字符串.
            ckpt_path (str): CLIP模型不支持自定义检查点，这个参数不影响行为，但保留以保持接口一致性.
        """
        self.image_size = image_size
        self.patch_size = patch_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # clip.load() 会返回模型和它专用的图像预处理器
        self.model, self.transform = clip.load(model_name, device=self.device)
        self.model.eval()
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        print(f"CLIP model '{model_name}' loaded on device: {self.device}")

        with torch.no_grad():
            text_prompts = [f"A photo of a {class_name}" for class_name in imagenet_classes]
            text_tokens = clip.tokenize(text_prompts).to(self.device)
            self.text_features = self.model.encode_text(text_tokens)
            # 标准化文本特征
            self.text_features = self.text_features / self.text_features.norm(dim=-1, keepdim=True)

    def denormalize(self, image_tensor):
        mean = self.transform.transforms[-1].mean
        std = self.transform.transforms[-1].std
        for t, m, s in zip(image_tensor, mean, std):
            t.mul_(s).add_(m)
        image_pil = to_pil_image(image_tensor)
        return image_pil

    @torch.no_grad()
    def get_loss(self, image_tensor, true_label: int):
        """
        计算一个批量的图像和一个文本提示之间的CLIP相似度。
        这个方法将成为我们统一的评估器接口。

        Args:
            image_tensor (torch.Tensor): 形状为 [B, C, H, W] 的批量图像张量.
                                               注意：这些张量必须是经过CLIP专用预处理器处理过的。
            true_label (int): 该批量图像的真实标签索引 (0-999).

        Returns:
            numpy.ndarray: 包含每个图像相似度分数的数组，这将直接作为适应度。
        """   
        if image_tensor.dim() == 3:  # (C, H, W)
            image_tensor = image_tensor.unsqueeze(0)  # 转换为 (1, C, H, W)
        image_tensor = image_tensor.to(self.device)
        B = image_tensor.shape[0]  # 获取实际的 Batch Size (K)    
        image_features = self.model.encode_image(image_tensor)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # 计算余弦相似度并乘以logit_scale
        # logit_scale是CLIP学到的一个参数，用于将相似度扩展到合适的范围
        logit_scale = self.model.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ self.text_features.t()
        
        if isinstance(true_label, int):
            # 假设所有 K 张图片都对应同一个标签 (例如，从原始图片继承)
            # 将单个标签广播为 (B,) 形状的张量
            true_label = torch.full((B,), true_label, dtype=torch.long).to(self.device)
        elif isinstance(true_label, torch.Tensor):
            # 确保标签维度匹配 Batch Size
            if true_label.dim() == 0:
                # 处理 scalar tensor
                true_label = torch.full((B,), true_label.item(), dtype=torch.long).to(
                    self.device
                )
            elif true_label.shape[0] != B:
                raise ValueError(
                    f"Label batch size mismatch. Expected {B}, got {true_label.shape[0]}"
                )
            true_label = true_label.to(self.device)
        else:
            raise TypeError("true_label must be an integer or a torch.Tensor.")

        losses = self.loss_fn(logits_per_image, true_label)

        return losses.cpu().numpy()

    @torch.no_grad()
    def is_prediction_correct(self, image_tensor: torch.Tensor, true_label: int) -> bool:
        """
        对单个图像张量进行零样本分类，并判断结果是否正确。

        Args:
            image_tensor (torch.Tensor): 形状为 [C, H, W] 的预处理后张量。
            true_label (int): 真实标签的索引。

        Returns:
            bool: 如果预测正确则返回 True，否则返回 False。
        """
        input_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # 编码图像特征
        image_features = self.model.encode_image(input_tensor)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        
        # 计算与所有类别文本的相似度 (logits)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * image_features @ self.text_features.t()
        
        # 找到最相似的类别的索引
        predicted_label = torch.argmax(logits, dim=1).item()
        
        return predicted_label == true_label