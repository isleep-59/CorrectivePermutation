# src/ga/optimizer.py
# 确保将libs目录添加到sys.path，或者将其做成可安装的包
import sys
sys.path.append('./libs/GeneticAlgorithmPython')
import pygad
import numpy as np

# 导入你的自定义算子
from .custom_ops import ordered_crossover, swap_mutation

class GAOptimizer:
    def __init__(self, patch_manager, vit_evaluator, image_pil, true_label, ga_params, output_dir):
        self.patch_manager = patch_manager
        self.vit_evaluator = vit_evaluator
        self.original_patches = self.patch_manager.image_to_patches(image_pil)
        self.true_label = true_label
        self.ga_params = ga_params
        self.output_dir = output_dir

        os.makedirs(self.output_dir, exist_ok=True)

    def fitness_func(self, solution, solution_idx):
        """
        GA的适应度函数。
        pygad默认最大化适应度，而我们需要最小化loss，所以返回负loss。
        """
        # solution 是一个排列，例如 [10, 2, 5, ..., 195]
        reconstructed_image = self.patch_manager.reconstruct_from_patches(
            self.original_patches, solution.astype(int)
        )
        loss = self.vit_evaluator.get_loss(reconstructed_image, self.true_label)
        
        fitness = -loss
        return fitness

    def run(self):
        # 获取patch数量，作为基因数量
        num_genes = self.patch_manager.num_patches

        ga_instance = pygad.GA(
            num_generations=self.ga_params['num_generations'],
            num_parents_mating=self.ga_params['num_parents_mating'],
            fitness_func=self.fitness_func,
            sol_per_pop=self.ga_params['sol_per_pop'],
            num_genes=num_genes,
            gene_type=int,
            # 基因空间是0到num_genes-1的整数
            gene_space=list(range(num_genes)),
            # 关键：不允许重复的基因，因为这是个排列问题
            allow_duplicate_genes=False,
            parent_selection_type="sss",
            keep_parents=1,
            # 使用自定义的交叉和变异
            crossover_type=ordered_crossover,
            mutation_type=swap_mutation,
            mutation_probability=self.ga_params['mutation_probability'],
            # 可以添加回调函数来打印更详细的log
            on_generation=lambda ga_instance: print(f"Gen {ga_instance.generations_completed}, Best Fitness: {ga_instance.best_solution()[1]}")
        )
        
        ga_instance.run()
        
        solution, solution_fitness, solution_idx = ga_instance.best_solution()
        print("Best solution:", solution)
        print("Best fitness:", solution_fitness)
        
        # 保存结果
        plot_path = os.path.join(self.output_dir, "fitness_plot.png")
        ga_instance.plot_fitness(save_dir=plot_path)

        solution_path = os.path.join(self.output_dir, "best_permutation.npy")
        np.save(solution_path, solution)

        return solution, solution_fitness