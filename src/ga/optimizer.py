# src/ga/optimizer.py
# 确保将libs目录添加到sys.path，或者将其做成可安装的包
import sys
sys.path.append('./libs/GeneticAlgorithmPython')
import pygad
import numpy as np
import os
from torchvision.transforms.functional import to_pil_image

# 导入定义算子
from .custom_ops import pmx_crossover

class GAOptimizer:
    def __init__(self, patch_manager, evaluator, image_pil, true_label, ga_params, experiment_logger, image_output_dir):
        self.patch_manager = patch_manager
        self.evaluator = evaluator
        self.original_patches = self.patch_manager.image_to_patches(image_pil)
        self.true_label = true_label
        self.ga_params = ga_params
        self.exp_logger = experiment_logger
        self.image_output_dir = image_output_dir

    def _create_initial_population(self):
        """
        创建一个自定义的初始种群。
        第一个个体是原始顺序，其余的是随机排列。
        """
        sol_per_pop = self.ga_params['sol_per_pop']
        num_genes = self.patch_manager.num_patches
        pop_init_type = self.ga_params['pop_init_type']
        
        self.exp_logger.logger.info(f"Creating initial population of size {sol_per_pop} with {num_genes} genes.")

        # 创建一个基础排列 [0, 1, 2, ...]
        base_permutation = np.arange(num_genes)
        
        initial_population = []
        
        # 1. 添加原始顺序作为第一个个体 (基准)
        initial_population.append(base_permutation.copy())
        if pop_init_type == 'sequential':
            self.exp_logger.logger.info(f"Using SEQUENTIAL initialization for the rest of the population.")
        else:
            self.exp_logger.logger.info(f"Using RANDOM initialization for the rest of the population.")

        # 2. 生成剩余的随机排列个体
        # 我们需要生成 sol_per_pop - 1 个随机个体
        for _ in range(sol_per_pop - 1):
            # np.random.permutation 会返回一个新的、被打乱的数组副本
            if pop_init_type == 'random':
                random_permutation = np.random.permutation(base_permutation)
                initial_population.append(random_permutation)
            elif pop_init_type == 'sequential':
                initial_population.append(base_permutation.copy())
            
        return np.array(initial_population)

    def on_generation_callback(self, ga_instance):
        last_gen_fitness = ga_instance.last_generation_fitness
        
        # 使用 logger 属性进行文本记录
        self.exp_logger.logger.info(
            f"Gen {ga_instance.generations_completed:04d} | "
            f"Best Fitness: {np.max(last_gen_fitness):.6f} | "
        )
        
        # # 示例：每 10 代保存一次当前最优解对应的图片
        # if ga_instance.generations_completed % 10 == 0:
        #     best_solution, _, _ = ga_instance.best_solution()
            
        #     # 重建图像
        #     img_tensor = self.patch_manager.reconstruct_from_patches(
        #         self.original_patches, best_solution.astype(int)
        #     )
        #     # 反归一化并转换为PIL Image (这一步对于可视化很重要)
        #     # 注意: 这里的mean和std需要和你预处理时的一致
        #     mean = [0.485, 0.456, 0.406]
        #     std = [0.229, 0.224, 0.225]
        #     unnormalized_tensor = img_tensor.squeeze(0).cpu()
        #     for t, m, s in zip(unnormalized_tensor, mean, std):
        #         t.mul_(s).add_(m)
        #     best_image_pil = to_pil_image(unnormalized_tensor)

        #     # 使用 exp_logger 保存图片
        #     image_save_path = os.path.join(self.image_output_dir, f'best_image_gen_{ga_instance.generations_completed:04d}.png')
        #     self.exp_logger.save_image(best_image_pil, image_save_path)

        # 每 10 代保存一次当前最优解
        if ga_instance.generations_completed % 10 == 0:
            best_solution, _, _ = ga_instance.best_solution()
            solution_output_dir = os.path.join(self.image_output_dir, 'solutions')
            os.makedirs(solution_output_dir, exist_ok=True)
            solution_path = os.path.join(solution_output_dir, f'best_permutation_gen_{ga_instance.generations_completed:04d}.npy')
            self.exp_logger.save_array(best_solution, solution_path)

    def fitness_func(self, ga_instance, solution, solution_idx):
        """
        GA的适应度函数。
        默认以batch的形式处理数据。
        pygad默认最大化适应度，而我们需要最小化loss，所以返回负loss。
        """
        # solution 是一个排列，例如 [10, 2, 5, ..., 195]
        reconstructed_image = self.patch_manager.reconstruct_from_patches(
            self.original_patches, solution.astype(int)
        )
        losses = self.evaluator.get_loss(reconstructed_image, self.true_label)
        
        batch_fitness = -losses
        return batch_fitness

    def run(self):
        # 获取patch数量，作为基因数量
        num_genes = self.patch_manager.num_patches
        initial_population = self._create_initial_population()

        self.exp_logger.logger.info("Initializing PyGAD instance...")

        ga_instance = pygad.GA(
            num_generations=self.ga_params['num_generations'],
            num_parents_mating=self.ga_params['num_parents_mating'],
            initial_population=initial_population,
            fitness_func=self.fitness_func,
            fitness_batch_size=self.ga_params['sol_per_pop'],
            sol_per_pop=self.ga_params['sol_per_pop'],
            num_genes=num_genes,
            gene_type=int,
            # 基因空间是0到num_genes-1的整数
            gene_space=list(range(num_genes)),
            # 关键：不允许重复的基因，因为这是个排列问题
            allow_duplicate_genes=False,
            parent_selection_type="tournament",
            keep_parents=1,
            # 使用自定义的交叉和变异
            crossover_type=pmx_crossover,
            crossover_probability=self.ga_params['crossover_probability'],
            mutation_type="swap",
            mutation_probability=self.ga_params['mutation_probability'],
            # 可以添加回调函数来打印更详细的log
            on_generation=self.on_generation_callback,
        )
        
        self.exp_logger.logger.info("Starting GA optimization...")
        ga_instance.run()
        self.exp_logger.logger.info("GA optimization finished.")
        
        solution, solution_fitness, solution_idx = ga_instance.best_solution()
        self.exp_logger.logger.info(f"Best solution found with fitness: {solution_fitness}")
        self.exp_logger.logger.info(f"Best solution: {solution}")

        # # 使用 exp_logger 保存最终的解 (NumPy 数组)
        # solution_path = os.path.join(self.image_output_dir, "best_permutation.npy")
        # self.exp_logger.save_array(solution, solution_path)

        # 重建图像
        img_tensor = self.patch_manager.reconstruct_from_patches(
            self.original_patches, solution.astype(int)
        )
        # 反归一化并转换为PIL Image (这一步对于可视化很重要)
        # 注意: 这里的mean和std需要和你预处理时的一致
        # mean = [0.485, 0.456, 0.406]
        # std = [0.229, 0.224, 0.225]
        # unnormalized_tensor = img_tensor.squeeze(0).cpu()
        # for t, m, s in zip(unnormalized_tensor, mean, std):
        #     t.mul_(s).add_(m)
        # best_image_pil = to_pil_image(unnormalized_tensor)
        img_tensor = img_tensor.squeeze(0).cpu()

        # 记录最终分类结果是否正确
        is_correct = self.evaluator.is_prediction_correct(img_tensor, self.true_label)
        if is_correct:
            self.exp_logger.logger.info("The best solution results in a CORRECT classification.")
        else:
            self.exp_logger.logger.info("The best solution results in an INCORRECT classification.")

        best_image_pil = self.evaluator.denormalize(img_tensor)
        # 使用 exp_logger 保存图片
        image_save_path = os.path.join(self.image_output_dir, f'best_image_gen_{ga_instance.generations_completed:04d}.png')
        self.exp_logger.save_image(best_image_pil, image_save_path)

        # 保存适应度曲线图
        # pygad v3+ 支持 save_dir 参数
        plot_path = os.path.join(self.image_output_dir, "fitness_plot.png")
        ga_instance.plot_fitness(save_dir=plot_path)
        # self.exp_logger.logger.info(f"Fitness plot saved to: {self.image_output_dir}")
        
        # print("Best solution:", solution)
        # print("Best fitness:", solution_fitness)
        
        # # 保存结果
        # plot_path = os.path.join(self.output_dir, "fitness_plot.png")
        # ga_instance.plot_fitness(save_dir=plot_path)

        # solution_path = os.path.join(self.output_dir, "best_permutation.npy")
        # np.save(solution_path, solution)

        return solution, solution_fitness