# run.py
import yaml
import argparse
import os
import random
import time
from glob import glob
from PIL import Image
from tqdm import tqdm # 用于显示进度条，非常推荐

from src.data.patch_manager import PatchManager
from src.models.vit_evaluator import ViTEvaluator
from src.models.resnet_evaluator import ResNetEvaluator
from src.models.clip_evaluator import CLIPEvaluator
from src.ga.optimizer import GAOptimizer
from src.utils.imagenet_utils import get_label_from_path # 这是一个你需要创建的辅助函数

def run_optimization_on_image(image_path, true_label, output_dir, patch_manager, vit_evaluator, ga_params):
    """
    对单张图片执行完整的GA优化流程。
    """
    try:
        print(f"--- Processing image: {os.path.basename(image_path)} ---")
        image_pil = Image.open(image_path).convert('RGB')
        
        optimizer = GAOptimizer(
            patch_manager=patch_manager,
            vit_evaluator=vit_evaluator,
            image_pil=image_pil,
            true_label=true_label,
            ga_params=ga_params,
            output_dir=output_dir  # 传入为该图片指定的输出目录
        )
        
        best_solution, best_fitness = optimizer.run()
        print(f"Finished processing. Best fitness: {best_fitness:.4f}")
        print(f"Results saved to: {output_dir}")

    except Exception as e:
        print(f"!!! Failed to process image {image_path}. Error: {e}")


def main(args):
    # 1. 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # 2. 初始化共享组件 (只需一次)
    print("Initializing models...")
    patch_manager = PatchManager()
    vit_evaluator = ViTEvaluator(model_name=config['model_name'], device=config['device'])
    
    # 3. 创建本次实验的主输出目录
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    experiment_output_dir = os.path.join(
        config['output_base_dir'], 
        f"{config['experiment_name']}_{timestamp}"
    )
    # os.makedirs(experiment_output_dir, exist_ok=True)
    # exp_logger.logger.info(f"Experiment results will be saved in: {experiment_output_dir}")
    exp_logger = ExperimentLogger(output_dir=experiment_output_dir)

    exp_logger.logger.info(f"Experiment started: {config['experiment_name']}")
    exp_logger.logger.info(f"Output directory: {experiment_output_dir}")

    # 3. 初始化共享组件 (只需一次)
    exp_logger.logger.info("Initializing models...")

    EVALUATOR_MAP = {
        'vit': ViTEvaluator,
        'resnet': ResNetEvaluator,
        'clip': CLIPEvaluator,
        # 未来如果新增 DINOEvaluator，只需在这里加一行
        # 'dino': DINOEvaluator,
    }
    evaluator_name = config['evaluator']
    evaluator_class = EVALUATOR_MAP.get(evaluator_name)
    if not evaluator_class:
        raise ValueError(f"Unknown evaluator type: '{evaluator_name}'. Available options are: {list(EVALUATOR_MAP.keys())}")
    evaluator_params = {
        'model_name': config['model_name'],
        'pretrained': config['pretrained'],
        'device': config['device'],
        'ckpt_path': config['ckpt_path'],
    }
    evaluator = evaluator_class(**evaluator_params)

    exp_logger.logger.info(f"Using evaluator model: {config['model_name']} (pretrained={config['pretrained']}) on {config['device']} with checkpoint {config['ckpt_path']}")

    patch_manager = PatchManager(evaluator.transform)

    # 4. 根据模式执行
    run_mode = args.mode
    if run_mode == 'single':
        print("\n=== Running in SINGLE image mode ===")
        settings = config['single_image_settings']
        image_name = os.path.splitext(os.path.basename(settings['image_path']))[0]
        output_dir = os.path.join(experiment_output_dir, image_name)
        
        run_optimization_on_image(
            image_path=settings['image_path'],
            true_label=settings['true_label'],
            output_dir=output_dir,
            patch_manager=patch_manager,
            vit_evaluator=vit_evaluator,
            ga_params=config['ga_params']
        )

    elif run_mode == 'dataset':
        print("\n=== Running in DATASET mode ===")
        settings = config['dataset_settings']
        
        # 搜集所有图片路径
        # 这里假设图片在子目录中，例如 .../val/n01440764/*.JPEG
        image_paths = glob(os.path.join(settings['dataset_path'], '*/*.JPEG'))
        
        if settings['shuffle']:
            random.shuffle(image_paths)
            
        if settings['num_images_to_process'] > 0:
            image_paths = image_paths[:settings['num_images_to_process']]
            
        print(f"Found {len(image_paths)} images to process.")

        # 遍历图片并执行优化
        for image_path in tqdm(image_paths, desc="Processing dataset"):
            # 从路径中获取标签 (需要你实现这个辅助函数)
            # 例如，从 '.../n01440764/...' 文件夹名中提取标签
            true_label = get_label_from_path(image_path, config.get('class_mapping_file'))
            if true_label is None:
                print(f"Warning: Could not determine label for {image_path}. Skipping.")
                continue

            # 为每张图片创建独立的输出文件夹
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            class_name = os.path.basename(os.path.dirname(image_path))
            output_dir = os.path.join(experiment_output_dir, class_name, image_name)

            run_optimization_on_image(
                image_path=image_path,
                true_label=true_label,
                output_dir=output_dir,
                patch_manager=patch_manager,
                vit_evaluator=vit_evaluator,
                ga_params=config['ga_params']
            )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run GA-based ViT patch optimization.")
    parser.add_argument('--config', type=str, default='configs/base_experiment.yaml',
                        help='Path to the experiment configuration file.')
    parser.add_argument('--mode', type=str, choices=['single', 'dataset'], required=True,
                        help="Execution mode: 'single' for one image, 'dataset' for a collection.")
    
    args = parser.parse_args()
    main(args)