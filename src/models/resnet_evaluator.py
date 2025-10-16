# src/models/resnet_evaluator.py
import torch
import timm
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

class ResNetEvaluator:
    # resnet18.a1_in1k resnet34.a1_in1k resnet50.a1_in1k
    def __init__(self, model_name="resnet18.a1_in1k", pretrained=False, device="cuda", ckpt_path=None, image_size=224, patch_size=16):
        """
        Args:
            model_name (str): timm支持的模型名称, e.g., 'resnet18.a1_in1k', 'resnet34.a1_in1k', 'resnet50.a1_in1k'.
            pretrained (bool): 是否加载预训练权重.
            device (str): PyTorch设备字符串.
            ckpt_path (str): 如果提供了路径，则从该检查点加载模型权重.
        """
        self.image_size = image_size
        self.patch_size = patch_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(
            model_name,
            pretrained=True,
            pretrained_cfg_overlay=dict(file=ckpt_path),
        ).to(self.device) if pretrained else timm.create_model(model_name, pretrained=False).to(self.device)

        eval_crop_ratio = 0.875 
        resize_size = int(self.image_size / eval_crop_ratio)
        # interpolation=3 对应于 BICUBIC，这是timm和DeiT中常用的插值方法
        # 它通常比默认的 BILINEAR 效果稍好
        self.transform = transforms.Compose([
            transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.model.eval()  # 确保是评估模式
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    def denormalize(self, image_tensor):
        mean = self.transform.transforms[-1].mean
        std = self.transform.transforms[-1].std
        for t, m, s in zip(image_tensor, mean, std):
            t.mul_(s).add_(m)
        image_pil = to_pil_image(image_tensor)
        return image_pil

    @torch.no_grad()  # 推理时不需要计算梯度
    def get_loss(self, image_tensor, true_label):
        """计算给定图像tensor和真实标签的交叉熵损失"""
        if image_tensor.dim() == 3:  # (C, H, W)
            image_tensor = image_tensor.unsqueeze(0)  # 转换为 (1, C, H, W)

        image_tensor = image_tensor.to(self.device)
        B = image_tensor.shape[0]  # 获取实际的 Batch Size (K)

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

        output = self.model(image_tensor)
        losses = self.loss_fn(output, true_label)
        return losses.cpu().numpy()

    @torch.no_grad()
    def is_prediction_correct(self, image_tensor, true_label):
        """
        对单个图像张量进行推理，并判断其分类结果是否正确。

        Args:
            image_tensor (torch.Tensor): 形状为 [C, H, W] 的预处理后张量。
            true_label (int): 真实标签的索引。

        Returns:
            bool: 如果预测正确则返回 True，否则返回 False。
        """
        # 模型期望一个batch，所以我们添加一个batch维度
        input_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # 获取模型的输出logits
        logits = self.model(input_tensor)
        
        # 找到logits中最大值的索引，即预测的类别
        predicted_label = torch.argmax(logits, dim=1).item()
        
        return predicted_label == true_label