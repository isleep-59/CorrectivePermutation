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
from src.utils.imagenet_utils import get_label_from_path
from src.utils.experiment_logger import ExperimentLogger

def run_optimization_on_image(image_path, true_label, image_output_dir, patch_manager, evaluator, ga_params, exp_logger, wrong_only):
    """
    对单张图片执行完整的GA优化流程。
    """
    try:
        exp_logger.logger.info(f"Processing image: {os.path.basename(image_path)}")
        image_pil = Image.open(image_path).convert('RGB')
        # save original image
        os.makedirs(image_output_dir, exist_ok=True)
        image_save_path = os.path.join(image_output_dir, 'original_image.png')
        exp_logger.save_image(image_pil, image_save_path)
        
        if wrong_only:
            image_tensor = patch_manager.preprocess_image(image_pil)
            is_correct = evaluator.is_prediction_correct(image_tensor, true_label)
            if is_correct:
                exp_logger.logger.info(f"Skipping image {os.path.basename(image_path)} as it is already correctly classified.")
                return

        optimizer = GAOptimizer(
            patch_manager=patch_manager,
            evaluator=evaluator,
            image_pil=image_pil,
            true_label=true_label,
            ga_params=ga_params,
            experiment_logger=exp_logger,
            image_output_dir=image_output_dir,
        )
        
        best_solution, best_fitness = optimizer.run()
        exp_logger.logger.info(f"Finished processing. Results saved to: {image_output_dir}")

    except Exception as e:
        exp_logger.logger.info(f"!!! Failed to process image {image_path}. Error: {e}")


def main(args):
    # 1. 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # 2. 创建本次实验的主输出目录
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
        exp_logger.logger.info("Running in SINGLE image mode")
        settings = config['single_image_settings']
        image_name = os.path.splitext(os.path.basename(settings['image_path']))[0]
        image_output_dir = os.path.join(experiment_output_dir, image_name)
        
        run_optimization_on_image(
            image_path=settings['image_path'],
            true_label=settings['true_label'],
            image_output_dir=image_output_dir,
            patch_manager=patch_manager,
            evaluator=evaluator,
            ga_params=config['ga_params'],
            exp_logger=exp_logger,
            wrong_only=config['wrong_only'],
        )

    elif run_mode == 'dataset':
        exp_logger.logger.info("Running in DATASET mode")
        settings = config['dataset_settings']
        
        # 搜集所有图片路径
        # 这里假设图片在子目录中，例如 .../val/n01440764/*.JPEG
        image_paths = glob(os.path.join(settings['dataset_path'], '*/*.JPEG'))
        
        if settings['shuffle']:
            random.shuffle(image_paths)
            
        if settings['num_images_to_process'] > 0:
            image_paths = image_paths[:settings['num_images_to_process']]
            
        exp_logger.logger.info(f"Found {len(image_paths)} images to process.")

        # 遍历图片并执行优化
        for image_path in tqdm(image_paths, desc="Processing dataset"):
            true_label = get_label_from_path(image_path, config['dataset_settings'].get('class_mapping_file'))
            if true_label is None:
                exp_logger.logger.info(f"Warning: Could not determine label for {image_path}. Skipping.")
                continue

            # 为每张图片创建独立的输出文件夹
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            # class_name = os.path.basename(os.path.dirname(image_path))
            class_name = str(true_label)  # 使用标签索引作为文件夹名，更通用
            image_output_dir = os.path.join(experiment_output_dir, class_name, image_name)

            run_optimization_on_image(
                image_path=image_path,
                true_label=true_label,
                image_output_dir=image_output_dir,
                patch_manager=patch_manager,
                evaluator=evaluator,
                ga_params=config['ga_params'],
                exp_logger=exp_logger,
                wrong_only=config['wrong_only'],
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run GA-based ViT patch optimization.")
    parser.add_argument('--config', type=str, default='configs/base_experiment.yaml',
                        help='Path to the experiment configuration file.')
    parser.add_argument('--mode', type=str, choices=['single', 'dataset'], required=True,
                        help="Execution mode: 'single' for one image, 'dataset' for a collection.")
    
    args = parser.parse_args()
    main(args)