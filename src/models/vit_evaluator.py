# src/models/vit_evaluator.py
import torch
import timm

class ViTEvaluator:
    def __init__(self, model_name='deit_base_patch16_224', device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = timm.create_model(model_name, pretrained=True).to(self.device)
        self.model.eval() # 确保是评估模式
        self.loss_fn = torch.nn.CrossEntropyLoss()

    @torch.no_grad() # 推理时不需要计算梯度
    def get_loss(self, image_tensor, true_label):
        """计算给定图像tensor和真实标签的交叉熵损失"""
        image_tensor = image_tensor.to(self.device)
        true_label = torch.tensor([true_label]).to(self.device)
        
        output = self.model(image_tensor)
        loss = self.loss_fn(output, true_label)
        return loss.item()