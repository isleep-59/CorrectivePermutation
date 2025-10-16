# src/utils/experiment_logger.py
import logging
import sys
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class ExperimentLogger:
    def __init__(self, output_dir: str, log_filename: str = 'run.log'):
        """
        一个统一的实验记录器，用于处理文本日志、图片和数据文件的保存。

        Args:
            output_dir (str): 本次实验所有产物的根目录。
            log_filename (str): 文本日志的文件名。
        """
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 将文本logger作为类的一个属性
        self.logger = self._setup_text_logger(
            name='Experiment',
            log_file=os.path.join(self.output_dir, log_filename)
        )

    def _setup_text_logger(self, name, log_file):
        """私有方法，用于配置文本日志记录器。"""
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)

        if logger.hasHandlers():
            logger.handlers.clear()

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        return logger

    def save_image(self, image: Image.Image, save_path: str):
        """
        保存PIL Image对象到实验目录。

        Args:
            image (Image.Image): 要保存的图片。
            filename (str): 文件名 (e.g., 'best_image.png').
        """
        try:
            image.save(save_path)
            # self.logger.info(f"Image saved to: {save_path}")
        except Exception as e:
            self.logger.error(f"Failed to save image to {save_path}. Error: {e}")

    def save_plot(self, fig: plt.Figure, save_path: str):
        """
        保存matplotlib Figure对象到实验目录。

        Args:
            fig (plt.Figure): 要保存的图表。
            filename (str): 文件名 (e.g., 'fitness_plot.png').
        """
        try:
            fig.savefig(save_path, bbox_inches='tight')
            # self.logger.info(f"Plot saved to: {save_path}")
            plt.close(fig) # 保存后关闭图像，释放内存
        except Exception as e:
            self.logger.error(f"Failed to save plot {save_path}. Error: {e}")

    def save_array(self, array: np.ndarray, save_path: str):
        """
        保存NumPy数组到实验目录。

        Args:
            array (np.ndarray): 要保存的数组。
            filename (str): 文件名 (e.g., 'best_solution.npy').
        """
        try:
            np.save(save_path, array)
            # self.logger.info(f"NumPy array saved to: {save_path}")
        except Exception as e:
            self.logger.error(f"Failed to save array to {save_path}. Error: {e}")