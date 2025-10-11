# src/ga/custom_ops.py

import numpy as np

def pmx_crossover(parents, offspring_size, ga_instance):
    """
    Implements the Partially-Mapped Crossover (PMX) for permutation-based chromosomes.

    Args:
        parents (numpy.ndarray): The selected parents for mating.
        offspring_size (tuple): The size of the offspring to be produced.
        ga_instance: The instance of the pygad.GA class.

    Returns:
        numpy.ndarray: A numpy array of the generated offspring.
    """

    if ga_instance.gene_type_single == True:
        offspring = numpy.empty(offspring_size, dtype=ga_instance.gene_type[0])
    else:
        offspring = numpy.empty(offspring_size, dtype=object)

    for k in range(offspring_size[0]):
        if not (ga_instance.crossover_probability is None):
            probs = numpy.random.random(size=parents.shape[0])
            indices = list(set(numpy.where(probs <= ga_instance.crossover_probability)[0]))

            if len(indices) == 0:
                offspring[k, :] = parents[k % parents.shape[0], :]
                continue
            elif len(indices) == 1:
                parent1_idx = indices[0]
                parent2_idx = parent1_idx
            else:
                indices = random.sample(indices, 2)
                parent1_idx = indices[0]
                parent2_idx = indices[1]
        else:
            parent1_idx = k % parents.shape[0]
            parent2_idx = (k + 1) % parents.shape[0]

        parent1 = parents[parent1_idx, :]
        parent2 = parents[parent2_idx, :]

        num_genes = parents.shape[1]
        
        # 选择两个随机交叉点
        cut1, cut2 = np.sort(np.random.choice(np.arange(num_genes), 2, replace=False))

        # 交换中间片段
        child1 = -np.ones(num_genes, dtype=int)
        child2 = -np.ones(num_genes, dtype=int)

        child1[cut1:cut2+1] = parent2[cut1:cut2+1]
        child2[cut1:cut2+1] = parent1[cut1:cut2+1]

        # 建立映射
        mapping1 = {parent2[i]: parent1[i] for i in range(cut1, cut2 + 1)}
        mapping2 = {parent1[i]: parent2[i] for i in range(cut1, cut2 + 1)}

        # 填充剩余部分
        for i in range(num_genes):
            if i >= cut1 and i <= cut2:
                continue

            # 填充 child1
            gene = parent1[i]
            while gene in child1: # 如果基因已存在于child1的交换片段中
                gene = mapping1[gene] # 根据映射关系找到新的基因
            child1[i] = gene

            # 填充 child2
            gene = parent2[i]
            while gene in child2: # 如果基因已存在于child2的交换片段中
                gene = mapping2[gene] # 根据映射关系找到新的基因
            child2[i] = gene
        
        offspring[k, :] = child1
        # 确保不会生成过多的子代
        # if len(offspring) < offspring_size[0]:
        #     offspring.append
        #     offspring.append(child2)

        return offspring