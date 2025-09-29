# src/data/patch_manager.py
import torch
from torchvision import transforms

class PatchManager:
    def __init__(self, image_size=224, patch_size=16):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches_per_dim = image_size // patch_size
        self.num_patches = self.num_patches_per_dim ** 2
        
        # 预处理需要和DeiT模型保持一致
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def image_to_patches(self, image_pil):
        """将PIL Image转换为patches tensor列表"""
        img_tensor = self.transform(image_pil)
        # B, C, H, W -> B, C, (P_H*p), (P_W*p) -> B, (P_H*P_W), C*p*p
        patches = img_tensor.unfold(1, 3, 3).unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        patches = patches.contiguous().view(1, 3, -1, self.patch_size, self.patch_size)
        #FIXME: 没有验证维度是否对齐
        patches = patches.permute(0, 2, 1, 3, 4).squeeze(0) # (num_patches, C, patch_size, patch_size)
        return patches

    def reconstruct_from_patches(self, patches, permutation):
        """根据给定的permutation重组patches"""
        assert len(permutation) == self.num_patches
        # 根据permutation对patches进行重排序
        permuted_patches = patches[torch.tensor(permutation)]
        
        # 将patches重建成图像tensor
        # (num_patches, C, p, p) -> (P_H, P_W, C, p, p)
        restored_patches = permuted_patches.view(
            self.num_patches_per_dim, self.num_patches_per_dim, 3, self.patch_size, self.patch_size
        )
        # (P_H, P_W, C, p, p) -> (C, P_H, p, P_W, p) -> (C, H, W)
        #FIXME: 没有验证维度是否对齐
        restored_img = restored_patches.permute(2, 0, 3, 1, 4).contiguous()
        restored_img = restored_img.view(3, self.image_size, self.image_size)
        return restored_img.unsqueeze(0) # 添加batch维度