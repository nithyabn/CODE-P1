import random
import numpy, math, numpy as np
# from DNFN import FGGWO_fitness





import random
import numpy


def conv_GWO (lb, ub, dim, SearchAgents_no, Max_iter, g_c_s_t):

    def check_bound(position):  # check whether the updated position is within bound or not
        data = []
        for i in range(len(position)):
            if (position[i] not in data) and (position[i] in Positions):
                data.append(position[i])
            else:
                temp = random.choice(Positions)
                while temp in data:
                    temp = random.choice(Positions)
                data.append(temp)
        return data

    def bound(value):  # make value within bound
        for l in range(len(value)):
            if (value[l] in Positions):
                return value[l]
            else:
                return random.choice(Positions)


############# fitness objective function ###############
    def Fit(soln, g_c_s_t):  # creating function for fitness
        S = []
        for i in range(len(soln)):
            s = 0
            for j in range(len(soln[i])):
                s += np.mean(soln[i][j] * (g_c_s_t[i] - g_c_s_t[j]))
                # s += soln[i][j] * random.random()
                f = 1 / s
                S.append(f)
            return S

    def solution(N, M): # generating solution
        data = []
        for i in range(N):  # N rows, M columns
            tem = []
            for j in range(M): tem.append(random.random())  # random values
            data.append(tem)
        return data


    # initialize alpha, beta, and delta_pos
    Alpha_pos = numpy.zeros(dim)
    Alpha_score = float("inf")

    Beta_pos = numpy.zeros(dim)
    Beta_score = float("inf")

    Delta_pos = numpy.zeros(dim)
    Delta_score = float("inf")

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    # Initialize the positions of search agents
    Positions = numpy.asarray(solution(SearchAgents_no,dim))
    for i in range(dim):
        Positions[:, i] = numpy.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]

    Convergence_curve = numpy.zeros(Max_iter)
    l = 0

    # Main loop
    new_pos=[]
    while(l<Max_iter):
        for i in range(0, SearchAgents_no):

            # Return back the search agents that go beyond the boundaries of the search space
            for j in range(dim):
                Positions[i, j] = numpy.clip(Positions[i, j], lb[j], ub[j])


            # Calculate objective function for each search agent
            soln =  numpy.array(Fit(Positions, g_c_s_t))
            fitness = soln[i]

            # Update Alpha, Beta, and Delta
            if fitness < Alpha_score:
                Alpha_score = fitness;  # Update alpha
                Alpha_pos = Positions[i, :].copy()

            if (fitness > Alpha_score and fitness < Beta_score):
                Beta_score = fitness  # Update beta
                Beta_pos = Positions[i, :].copy()

            if (fitness > Alpha_score and fitness > Beta_score and fitness < Delta_score):
                Delta_score = fitness  # Update delta
                Delta_pos = Positions[i, :].copy()
        ################## -----------Updation in a -------------------#############

        a = 2 - l * ((2) / Max_iter);  # a decreases linearly from2 to 0


        # Update the Position of search agents including omegas
        for i in range(0, SearchAgents_no):
            for j in range(0, dim):

                r1 = random.random()  # r1 is a random number in [0,1]
                r2 = random.random()  # r2 is a random number in [0,1]

                A1 = 2 * a * r1 - a;  # Equation (3.3)
                C1 = 2 * r2;  # Equation (3.4)

                D_alpha = abs(C1 * Alpha_pos[j] - Positions[i, j]);  # Equation (3.5)-part 1
                X1 = Alpha_pos[j] - A1 * D_alpha;  # Equation (3.6)-part 1

                r1 = random.random()
                r2 = random.random()

                A2 = 2 * a * r1 - a;  # Equation (3.3)
                C2 = 2 * r2;  # Equation (3.4)

                D_beta = abs(C2 * Beta_pos[j] - Positions[i, j]);  # Equation (3.5)-part 2
                X2 = Beta_pos[j] - A2 * D_beta;  # Equation (3.6)-part 2

                r1 = random.random()
                r2 = random.random()

                A3 = 2 * a * r1 - a;  # Equation (3.3)
                C3 = 2 * r2;  # Equation (3.4)

                D_delta = abs(C3 * Delta_pos[j] - Positions[i, j]);  # Equation (3.5)-part 3
                X3 = Delta_pos[j] - A3 * D_delta;  # Equation (3.5)-part 3

                Positions[i, j] = (X1 + X2 + X3) / 3  # Equation (3.7)


        Convergence_curve[l] = Alpha_score;
        print('Alpha_score',Alpha_score)

        if (l % 1 == 0):
            print(['At iteration ' + str(l+1) + ' the best fitness is ' + str(Alpha_score)])

        l = l+1
    best = numpy.argmin(Alpha_score)

    new_pos.append(check_bound(Positions[i]))
    return new_pos[best]

    # return Alpha_score


def improved_GWO (lb, ub, dim, SearchAgents_no, Max_iter, g_c_s_t):
    # Max_iter=1000
    # lb=-100
    # ub=100
    # dim=30
    # SearchAgents_no=5
    def check_bound(position):  # check whether the updated position is within bound or not
        data = []
        for i in range(len(position)):
            if (position[i] not in data) and (position[i] in Positions):
                data.append(position[i])
            else:
                temp = random.choice(Positions)
                while temp in data:
                    temp = random.choice(Positions)
                data.append(temp)
        return data

    def bound(value):  # make value within bound
        for l in range(len(value)):
            if (value[l] in Positions):
                return value[l]
            else:
                return random.choice(Positions)


############# fitness objective function ###############
    def Fit(soln, g_c_s_t):  # creating function for fitness
        S = []
        for i in range(len(soln)):
            s = 0
            for j in range(len(soln[i])):
                s += np.mean(soln[i][j] * (g_c_s_t[i]- g_c_s_t[j]))
                # s += soln[i][j] * random.random()
                f = 1 / s
                S.append(f)
            return S

    def solution(N, M): # generating solution
        data = []
        for i in range(N):  # N rows, M columns
            tem = []
            for j in range(M): tem.append(random.random())  # random values
            data.append(tem)
        return data


    # initialize alpha, beta, and delta_pos
    Alpha_pos = numpy.zeros(dim)
    Alpha_score = float("inf")

    Beta_pos = numpy.zeros(dim)
    Beta_score = float("inf")

    Delta_pos = numpy.zeros(dim)
    Delta_score = float("inf")

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    # Initialize the positions of search agents
    Positions = numpy.asarray(solution(SearchAgents_no,dim))
    for i in range(dim):
        Positions[:, i] = numpy.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]

    Convergence_curve = numpy.zeros(Max_iter)
    l = 0

    # Main loop
    new_pos=[]
    while(l<Max_iter):
        for i in range(0, SearchAgents_no):

            # Return back the search agents that go beyond the boundaries of the search space
            for j in range(dim):
                Positions[i, j] = numpy.clip(Positions[i, j], lb[j], ub[j])


            ########### Calculate objective function for each search agent######
            soln = numpy.array(Fit(Positions, g_c_s_t))# 4model_features
            fitness = soln[i]

            # Update Alpha, Beta, and Delta
            if fitness < Alpha_score:
                Alpha_score = fitness;  # Update alpha
                Alpha_pos = Positions[i, :].copy()

            if (fitness > Alpha_score and fitness < Beta_score):
                Beta_score = fitness  # Update beta
                Beta_pos = Positions[i, :].copy()

            if (fitness > Alpha_score and fitness > Beta_score and fitness < Delta_score):
                Delta_score = fitness  # Update delta
                Delta_pos = Positions[i, :].copy()
        ################## -----------Updation in a -------------------#############

        # a = 2 - l * ((2) / Max_iter);  # a decreases linearly from2 to 0

        psi= 3.14*l/Max_iter  #-----------Updation in a -------------------#
        a=2-(2* (np.sin(psi/2)**2))

        # Update the Position of search agents including omegas
        for i in range(0, SearchAgents_no):
            for j in range(0, dim):

                r1 = random.random()  # r1 is a random number in [0,1]
                r2 = random.random()  # r2 is a random number in [0,1]

                A1 = 2 * a * r1 - a;  # Equation (3.3)
                C1 = 2 * r2;  # Equation (3.4)

                D_alpha = abs(C1 * Alpha_pos[j] - Positions[i, j]);  # Equation (3.5)-part 1
                X1 = Alpha_pos[j] - A1 * D_alpha;  # Equation (3.6)-part 1

                r1 = random.random()
                r2 = random.random()

                A2 = 2 * a * r1 - a;  # Equation (3.3)
                C2 = 2 * r2;  # Equation (3.4)

                D_beta = abs(C2 * Beta_pos[j] - Positions[i, j]);  # Equation (3.5)-part 2
                X2 = Beta_pos[j] - A2 * D_beta;  # Equation (3.6)-part 2

                r1 = random.random()
                r2 = random.random()

                A3 = 2 * a * r1 - a;  # Equation (3.3)
                C3 = 2 * r2;  # Equation (3.4)

                D_delta = abs(C3 * Delta_pos[j] - Positions[i, j]);  # Equation (3.5)-part 3
                X3 = Delta_pos[j] - A3 * D_delta;  # Equation (3.5)-part 3

                # Positions[i, j] = (X1 + X2 + X3) / 3  # Equation (3.7)

                ########### Updated Equation ##################

                theta= np.arccos(1/3)
                Phi=(1/2)*np.arctan(i)
                W1=np.cos(theta)
                W2=(1/2)*np.sin(theta)*np.cos(Phi)
                W3=1-W1-W2
                # here W1+W2+W3=1

                Positions[i, j] =W1*X1+W2*X2+W3*X3


        Convergence_curve[l] = Alpha_score;
        # print('Alpha_score',Alpha_score)

        if (l % 1 == 0):
            print(['At iteration ' + str(l+1) + ' the best fitness is ' + str(Alpha_score)])

        l = l+1
    best = numpy.argmin(Alpha_score)

    new_pos.append(check_bound(Positions[i]))
    return new_pos[best]

    # return Alpha_score


# # main_execution og GWO
# l, u, dim, Search_agent, Max_iter = 0.1,1,4,4,50
# bs=improved_GWO(l, u, dim, Search_agent, Max_iter)
# print('bs',bs)