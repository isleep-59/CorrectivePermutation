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
        """
        将PIL Image转换为patches tensor列表
        Args:
            image_pil: PIL Image
        Returns:
            patches_flattened: (num_patches, C, patch_size, patch_size) tensor
        """    
        # 原始代码: img_tensor = self.transform(image_pil).unsqueeze(0) 得到 (B, C, H, W)
        # 修改后: 得到 (C, H, W)
        img_tensor = self.transform(image_pil)
        
        C, H, W = img_tensor.shape
        p = self.patch_size
        N = self.num_patches
        
        # (C, H, W) -> (C, H//p, p, W//p, p)
        patches_temp = img_tensor.reshape(C, H//p, p, W//p, p)
        
        # (C, H//p, p, W//p, p) -> (H//p, W//p, C, p, p)
        # 原始: permute(0, 2, 4, 1, 3, 5) 对应 (B, H/p, W/p, C, p, p)
        # 修改后: 对应 (H/p, W/p, C, p, p)
        patches = patches_temp.permute(1, 3, 0, 2, 4)
        
        # (H//p, W//p, C, p, p) -> (N, C, p, p)
        patches_flattened = patches.reshape(N, C, p, p)

        return patches_flattened

    def reconstruct_from_patches(self, patches, permutation):
        """
        根据给定的permutation重组patches
        
        Args:
            patches: (num_patches, C, patch_size, patch_size)
            permutation: (num_patches, )
        Returns:
            img_tensor: (C, H, W)
        """
        H, W = self.image_size, self.image_size
        p = self.patch_size
        # B维度被移除
        C = patches.shape[1] # C现在是索引 1

        assert len(permutation) == self.num_patches
        
        # 根据permutation对patches进行排序, (N, C, p, p)
        # 原始: patches[:, torch.tensor(permutation), :, :, :]
        # 修改后: 
        permuted_patches = patches[torch.tensor(permutation), :, :, :]
        
        # 将patches重建成图像tensor
        # (N, C, p, p) -> (H//p, W//p, C, p, p)
        permuted_patches_grid = permuted_patches.reshape(self.num_patches_per_dim, self.num_patches_per_dim, C, p, p)
        
        # (H//p, W//p, C, p, p) -> (C, H//p, p, W//p, p) -> (C, H, W)
        # 原始: permute(0, 3, 1, 4, 2, 5) 对应 (B, C, H/p, p, W/p, p)
        # 修改后: permute(2, 0, 3, 1, 4) 对应 (C, H/p, p, W/p, p)
        restored_img = permuted_patches_grid.permute(2, 0, 3, 1, 4).reshape(C, H, W)

        return restored_img