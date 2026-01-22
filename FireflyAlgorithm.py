
import math,random,numpy
import numpy as np
import time,warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
from numpy.linalg import norm


def fitness1(soln):                      #creating function for fitness
    S = []
    for i in range(len(soln)):
        s = 0
        for j in range(len(soln[i])):
            s += soln[i][j] * random.random()
            f = 1 / s
            S.append(f)
        return S



def fit_obj_minimize_error(soln, g_c_s_t):  # creating function for fitness
    S = []
    for i in range(len(soln)):
        s = 0
        # for j in range(len(soln[i])):
        s += np.mean(soln[i] * (g_c_s_t[i] - g_c_s_t[i+1]))
        f = s*10
        S.append(f)
        return S

#fitness function #

def alpha_new(alpha, NGen):
    # % alpha_n=alpha_0(1-delta)^NGen=10^(-4);
    # % alpha_0=0.9
    delta = 1 - (10 ** (-4) / 0.9) ** (1 / NGen)
    alpha = (1 - delta) * alpha
    return alpha



def conv_FFA(lb, ub, dim, n, MaxGeneration, AN):
    # General parameters

    # FFA parameters
    alpha = 0.5  # Randomness 0--1 (highly random)
    betamin = 0.20  # minimum value of beta
    gamma = 10  # Absorption coefficient
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    zn = numpy.ones(n)
    zn.fill(float("inf"))

    # ns(i,:)=Lb+(Ub-Lb).*rand(1,d);
    ns = numpy.zeros((n, dim))
    for i in range(dim):
        ns[:, i] = numpy.random.uniform(0, 1, n) * (ub[i] - lb[i]) + lb[i]
    Lightn = numpy.ones(n)
    Lightn.fill(float("inf"))

    # [ns,Lightn]=init_ffa(n,d,Lb,Ub,u0)

    convergence = []
    # s = solution()

    # Main loop
    current_fitness = []
    for k in range(0, MaxGeneration-1):  # start iterations

        # % This line of reducing alpha is optional
        alpha = alpha_new(alpha, MaxGeneration);

        # % Evaluate new solutions (for all n fireflies)
        soln = []
        for i in range(0, n):
            a = numpy.random.rand(n)
            soln.append(a)

        #### Fitness Objective Functuion for minimize the error ###

        zn = []
        for ii in range(len(soln)):
            zn_fit =(fit_obj_minimize_error(soln,AN[i])) #1*1
            # print(('fit',zn_fit))
            zn.append(zn_fit)

        curr_fit = min(zn)
        current_fitness.append(curr_fit)
        if k == 0:
            best_soln = soln[zn.index(current_fitness[k])]
        elif current_fitness[k - 1] > current_fitness[k]:
            current_fitness[k] = current_fitness[k - 1]
        else:
            best_soln = soln[zn.index(current_fitness[k])]

        Lightn = zn

        # Ranking fireflies by their light intensity/objectives

        Lightn = numpy.sort(zn)

        Index=numpy.argsort(soln[i])
        # Index = numpy.argsort(zn)
        ns = ns[Index, :]

        # Find the current best
        nso = ns
        Lighto = Lightn
        nbest = ns[0, :]
        Lightbest = min(Lightn)
        # Lightbest = Lightn[0]

        # % Move all fireflies to the better locations
        #    [ns]=ffa_move(n,d,ns,Lightn,nso,Lighto,nbest,...
        #          Lightbest,alpha,betamin,gamma,Lb,Ub);
        scale = []
        for b in range(dim):
            scale.append(abs(ub[b] - lb[b]))
        scale = numpy.array(scale)
        for i in range(0, n):
            # The attractiveness parameter beta=exp(-gamma*r)
            for j in range(0, n):
                r = numpy.sqrt(numpy.sum((ns[i, :] - ns[j, :]) ** 2));
                # r=1
                # Update moves
                r = math.sqrt(r)
                epsilon_i = random.uniform(0, 1)
                import numpy as np

                r1 = np.random.randint(0, 10)
                r2 = np.random.randint(0, 10)

                if Lightn[i] > Lighto[j]:  # Brighter and more attractive

                    beta0 = 1
                    beta = (beta0 - betamin) * math.exp(-gamma * r ** 2) + betamin
                    beta = beta0 * math.exp(-gamma * math.pow(r, 2)) * (Lightn[i] - Lightn[j]) + alpha * epsilon_i


                    tmpf = alpha * (numpy.random.rand(dim) - 0.8) * scale
                    ns[i, :] = ns[i, :] * (1 - beta) + nso[j, :] * beta + tmpf

            # % For output only
        fbest = Lightbest;

        # ns=numpy.clip(ns, lb, ub)
        if len(convergence) < 1:
            convergence.append(fbest)
        elif fbest > convergence[-1]:
            fbest = convergence[-1]

        IterationNumber = k
        BestQuality = fbest

        if (k % 1 == 0):
            print(['At iteration ' + str(k) + ' the best fitness is ' + str(abs(BestQuality))])
            convergence.append(BestQuality)
    convergence=(np.sort((convergence)))[::-1]
    np.save('fh_ff',convergence)
    return best_soln, convergence




def read_data(data):
    import csv
    #Read data from the csv file
    file_name = data                #dataset location
    datas = []
    with open(file_name, 'rt')as f:
        content = csv.reader(f)                        #read csv content
        for rows in content:                           #row of data
            tem = []
            for cols in rows:                          #attributes in each row
                tem.append(float(cols))             #add value to temporary array
            datas.append(tem)                         #add 1 row of array value to dataset
    return datas




# lb=0.1
# ub=0.5
# dim=4
# fin_features=np.asarray(read_data('final_feat.csv'))
# Best_S, conv_FH = conv_FFA(lb, ub, dim, 4, 50, fin_features)
# print('bs',Best_S)
# print('conv_FH',conv_FH)



