import numpy as np
import time
from copy import deepcopy


def fit_obj_minimize_error(soln, g_c_s_t):  # creating function for fitness
    S = []
    for i in range(len(soln)):
        s = 0
        # for j in range(len(soln[i])):
        s += np.mean(soln[i] * (g_c_s_t[i] - g_c_s_t[i+1]))
        f = s*10
        S.append(f)
        return f

class ParticleSwarmOptimization(object):

    def __init__(self, varsize, swarmsize, position, epochs, range0, range1, c1, c2):
        self.fitness_function = fit_obj_minimize_error
        self.varsize = varsize
        self.swarmsize = swarmsize
        self.epochs = epochs
        self.range0 = range0
        self.range1 = range1
        self.c1 = c1
        self.c2 = c2
        self.position = position
        self.velocity = np.zeros((swarmsize, varsize))
        self.pBest = position
        self.gBest = np.random.uniform(range0, range1, varsize)
        self.temp = self.gBest

    def get_fitness(self, particle):
        return np.mean(self.fitness_function(particle,np.random.uniform(0,1,size=(particle.shape))))

    def set_gBest(self, gBest):
        self.gBest = gBest

    def run(self, AN):

        v_max = 10
        w_max = 0.9
        w_min = 0.4

        gBest_collection = []
        start_time = time.clock()
        for iter in range(self.epochs-1):
            w = (self.epochs - iter) / self.epochs * (w_max - w_min) + w_min
            # w = 1 - iter/(self.epochs + 1)
            for i in range(self.swarmsize):
                r1 = np.random.random()
                r2 = np.random.random()
                position_i = self.position[i]
                new_velocity_i = w*self.velocity[i] \
                                 + self.c1*r1*(self.pBest[i] - position_i) \
                                 + self.c2*r2*(self.gBest - position_i)
                new_velocity_i = np.maximum(new_velocity_i, -0.1 * v_max)
                new_velocity_i = np.minimum(new_velocity_i, 0.1 * v_max)
                new_position_i = position_i + new_velocity_i

                new_position_i = np.maximum(new_position_i, self.range0)
                for j in range(self.varsize):
                    if new_position_i[j] > self.range1:
                        new_position_i[j] = np.random.uniform(self.range1 - 1, self.range1, 1)

                ####  fitness objective function #########
                fitness_new_pos_i = fit_obj_minimize_error(new_position_i, AN)

                fitness_pBest = self.get_fitness(self.pBest[i])
                fitness_gBest = self.get_fitness(self.gBest)
                if fitness_new_pos_i < (fitness_pBest):
                    self.pBest[i] = deepcopy(new_position_i)
                    if fitness_new_pos_i < (fitness_gBest):
                        self.gBest = deepcopy(new_position_i)
                self.velocity[i] = new_velocity_i
                self.position[i] = new_position_i
            new_fit=(self.get_fitness(self.gBest))
            if len(gBest_collection) <1:
                gBest_collection.append(new_fit)
            elif new_fit > gBest_collection[-1]:
                new_fit =  gBest_collection[-1]

            gBest_collection.append(new_fit)

            print('best',new_fit)
            print(self.get_fitness(self.gBest))
        gBest_collection = np.array(gBest_collection)
        gBest_collection=gBest_collection/10
        gBest_collection=(np.sort(abs(gBest_collection)))[::-1]
        # np.save('fh_pso',gBest_collection)
        return self.gBest, gBest_collection



# # main code
# dimension = 4
# range0 = 0.1
# range1 = 0.5
# population_size = 10
# max_ep = 50
# c1 = np.random.uniform(0, 1)
# c2 = np.random.uniform(0, 1)
#
# population = [np.random.uniform(range0, range1, dimension) for _ in range(population_size)]
# # pso main exexution
# PSO = ParticleSwarmOptimization(dimension, population_size, population, max_ep, range0,
#                                 range1, c1, c2)
#
# fin_features=np.asarray(read_data('final_feat.csv'))
# fitness_gBest, gBest_fitness_collection = PSO.run(fin_features)
# print('fitness_gBest', fitness_gBest)
# print('gBest_fitness_collection',gBest_fitness_collection)




