# src/data/patch_manager.py
import torch
from torchvision import transforms

class PatchManager:
    def __init__(self, transform, image_size=224, patch_size=16):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches_per_dim = image_size // patch_size
        self.num_patches = self.num_patches_per_dim ** 2
        self.transform = transform
       
        # eval_crop_ratio = 0.875 
        # resize_size = int(self.image_size / eval_crop_ratio)
        
        # # interpolation=3 对应于 BICUBIC，这是timm和DeiT中常用的插值方法
        # # 它通常比默认的 BILINEAR 效果稍好
        # self.transform = transforms.Compose([
        #     transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        #     transforms.CenterCrop(self.image_size),
        #     transforms.ToTensor(),
        #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        # ])

    def preprocess_image(self, image_pil):
        return self.transform(image_pil)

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
        # img_tensor = self.transform(image_pil)
        img_tensor = self.preprocess_image(image_pil)
        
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

    # def reconstruct_from_patches(self, patches, permutation):
    #     """
    #     根据给定的permutation重组patches
        
    #     Args:
    #         patches: (num_patches, C, patch_size, patch_size)
    #         permutation: (num_patches, )
    #     Returns:
    #         img_tensor: (C, H, W)
    #     """
    #     H, W = self.image_size, self.image_size
    #     p = self.patch_size
    #     # B维度被移除
    #     C = patches.shape[1] # C现在是索引 1

    #     assert len(permutation) == self.num_patches
        
    #     # 根据permutation对patches进行排序, (N, C, p, p)
    #     # 原始: patches[:, torch.tensor(permutation), :, :, :]
    #     # 修改后: 
    #     permuted_patches = patches[torch.tensor(permutation), :, :, :]
        
    #     # 将patches重建成图像tensor
    #     # (N, C, p, p) -> (H//p, W//p, C, p, p)
    #     permuted_patches_grid = permuted_patches.reshape(self.num_patches_per_dim, self.num_patches_per_dim, C, p, p)
        
    #     # (H//p, W//p, C, p, p) -> (C, H//p, p, W//p, p) -> (C, H, W)
    #     # 原始: permute(0, 3, 1, 4, 2, 5) 对应 (B, C, H/p, p, W/p, p)
    #     # 修改后: permute(2, 0, 3, 1, 4) 对应 (C, H/p, p, W/p, p)
    #     restored_img = permuted_patches_grid.permute(2, 0, 3, 1, 4).reshape(C, H, W)

    #     return restored_img

    def reconstruct_from_patches(self, patches, permutation):
        """
        根据给定的permutation(s)重组patches
        
        Args:
            patches: (num_patches, C, patch_size, patch_size) - 单个图像的patches
            permutation: (K, num_patches) 或 (num_patches, )。K为排列的数量。
        Returns:
            img_tensor: (K, C, H, W) 或 (C, H, W)
        """
        H, W = self.image_size, self.image_size
        p = self.patch_size
        C = patches.shape[1] # C现在是索引 1
        N = self.num_patches
        
        # 确保 permutation 是 PyTorch tensor
        if not isinstance(permutation, torch.Tensor):
             permutation = torch.tensor(permutation)

        # 确定 K 维度
        if permutation.dim() == 1:
            # 兼容单个排列 (N,); 视为 K=1
            K = 1
            permutation = permutation.unsqueeze(0) # 转换为 (1, N)
        elif permutation.dim() == 2:
            # 多个排列 (K, N)
            K = permutation.shape[0]
        else:
            raise ValueError("Permutation must be 1D or 2D.")

        assert permutation.shape[1] == N, f"Permutation length mismatch. Expected {N}, got {permutation.shape[1]}"
        
        # 根据 K 个 permutation 对 patches 进行排序
        # patches: (N, C, p, p)
        # permutation: (K, N)
        # 通过高级索引，得到 (K, N, C, p, p)
        permuted_patches = patches[permutation]
        
        # 将patches重建成图像tensor
        # (K, N, C, p, p) -> (K, H//p, W//p, C, p, p)
        grid_dim = self.num_patches_per_dim
        permuted_patches_grid = permuted_patches.reshape(K, grid_dim, grid_dim, C, p, p)
        
        # (K, H//p, W//p, C, p, p) -> (K, C, H//p, p, W//p, p) -> (K, C, H, W)
        # 索引: 0=K, 1=H/p, 2=W/p, 3=C, 4=p, 5=p
        restored_img = permuted_patches_grid.permute(0, 3, 1, 4, 2, 5).reshape(K, C, H, W)

        # # 如果输入只有一个 permutation，则移除 K 维度，保持 (C, H, W) 兼容性
        # if K == 1:
        #     return restored_img.squeeze(0) # 返回 (C, H, W)
            
        return restored_img # 返回 (K, C, H, W)