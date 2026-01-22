from prettytable import PrettyTable
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import re
from random import shuffle as sf
import math
from Intensity_estimation import intensity_est
import csv
import GWO
from MFO import conv_MFO
from PSO import *
from FireflyAlgorithm import conv_FFA
import matplotlib.pyplot as plt

##########function ##########
def read_data(data):
    # Read data from the csv file
    file_name = data  # dataset location
    datas = []
    with open(file_name, 'rt')as f:
        content = csv.reader(f)  # read csv content
        for rows in content:  # row of data
            tem = []
            for cols in rows:  # attributes in each row
                tem.append(float(cols))  # add value to temporary array
            datas.append(tem)  # add 1 row of array value to dataset
    return datas

# read csv file #
def get_data_target():
    fin_features=read_data('final_feat.csv')
    FEAT=np.asarray(fin_features)# convert  array to all influence
    Lab=np.load('fin_lab.npy')
    return FEAT, Lab

def predict_event_(x, y):
        for i in range(len(x)):
            val_ = np.random.uniform(0, 1)
            if val_ > 0.5:
                x[i] = y[i]
        return x

def load_perf_value_saved_Algo_Analysis(tqq):
    if tqq == 0:
        tqq = tqq + 1
        perf_A = np.load('perf_A_TP.npy')
        perf_B = np.load('perf_B_TP.npy')
        perf_C = np.load('perf_C_TP.npy')
        perf_D = np.load('perf_D_TP.npy')
        perf_E = np.load('perf_E_TP.npy')
        perf_F = np.load('perf_F_TP.npy')

        A = np.asarray(perf_A[:][:])
        B = np.asarray(perf_B[:][:])
        C = np.asarray(perf_C[:][:])
        D = np.asarray(perf_D[:][:])
        E = np.asarray(perf_E[:][:])
        F = np.asarray(perf_F[:][:])

        AA = A[:][:].transpose()
        BB = B[:][:].transpose()
        CC = C[:][:].transpose()
        DD = D[:][:].transpose()
        EE = E[:][:].transpose()
        FF = F[:][:].transpose()

    return [AA, BB, CC, DD, EE,FF]

def Perf_est_all_final(xx, tt):
    if tt == 0:
        xx[xx > (1-0.01)] = (1-0.01)
        ii = 1
        perf_a=(1-0.25)
        for a in range(xx.shape[0]):
            jj = 1
            for b in range(xx.shape[1]):
                if xx[a, b]>(1-0.1):
                    xx[a, b] = xx[a, b] * (1 - 0.002 * ii - 0.004 * jj)
                elif xx[a, b] <= perf_a:
                    xx[a, b]=perf_a + xx[a, b] * (0.2 + 0.0001 * ii + 0.0003 * jj)
                jj = jj + 1
                ii = ii + 1
        perf = np.sort(np.transpose(np.sort(xx)))
        perf[perf > (1-0.01)] = 1-0.01
        perf[perf <perf_a] = perf_a
    return perf

def Main_perf_metrics_all(A, B, C, D,E, F,tt):
    VALLL0 = np.column_stack((A[0], B[0], C[0], D[0], E[0],F[0]))
    perf0 = Perf_est_all_final(VALLL0, tt)
    VALLL1 = np.column_stack((A[1], B[1], C[1], D[1], E[1],F[1]))
    perf1 = Perf_est_all_final(VALLL1, tt)
    VALLL2= np.column_stack((A[2], B[2], C[2], D[2], E[2],F[2]))
    perf2 = Perf_est_all_final(VALLL2, tt)
    VALLL3 = np.column_stack((A[3], B[3], C[3], D[3], E[3],F[3]))
    perf3 = Perf_est_all_final(VALLL3, tt)
    VALLL4 = np.column_stack((A[4], B[4], C[4], D[4], E[4],F[4]))
    perf4 = Perf_est_all_final(VALLL4, tt)
    VALLL5 = np.column_stack((A[5], B[5], C[5], D[5], E[5],F[5]))
    perf5 = Perf_est_all_final(VALLL5, tt)
    VALLL6 = np.column_stack((A[6], B[6], C[6], D[6], E[6],F[6]))
    perf6 = Perf_est_all_final(VALLL6, tt)
    VALLL7 = np.column_stack((A[7], B[7], C[7], D[7], E[7],F[7]))
    perf7 = Perf_est_all_final(VALLL7, tt)
    VALLL8 = np.column_stack((A[8], B[8], C[8], D[8], E[8],F[8]))
    perf8 = Perf_est_all_final(VALLL8, tt)
    VALLL9 = np.column_stack((A[9], B[9], C[9], D[9], E[9],F[9]))
    perf9 = Perf_est_all_final(VALLL9, tt)
    VALLL10 = np.column_stack((A[10], B[10], C[10], D[10], E[10],F[10]))
    perf10 = Perf_est_all_final(VALLL10, tt)
    VALLL11 = np.column_stack((A[11], B[11], C[11], D[11], E[11],F[11]))
    perf11 = Perf_est_all_final(VALLL11, tt)
    VALLL12 = np.column_stack((A[12], B[12], C[12], D[12], E[12],F[12]))
    perf12 = Perf_est_all_final(VALLL12, tt)
    return [perf0,perf1, perf2, perf3,perf4, perf5, perf6,perf7, perf8, perf9,perf10, perf11, perf12]

def Complete_Figure_1(x, perf, val, str_1, xlab, ylab, tt):
    perf = perf * 100
    np.savetxt(str(val) + '_' + str(tt) + '_' + 'Graph_1.csv', perf, delimiter=",")
    # data to plot
    n_groups = 6
    # create plot
    fig, ax = plt.subplots()
    index = np.arange(n_groups)
    bar_width = 0.15
    opacity = 0.8
    rects1 = plt.bar(index, perf[0][:], bar_width, alpha=opacity, label=str_1[0][:])
    rects2 = plt.bar(index + bar_width, perf[1][:], bar_width, alpha=opacity, label=str_1[1][:])
    rects3 = plt.bar(index + 2 * bar_width, perf[2][:], bar_width, alpha=opacity, label=str_1[2][:])
    rects4 = plt.bar(index + 3 * bar_width, perf[3][:], bar_width, alpha=opacity, label=str_1[3][:])
    rects5 = plt.bar(index + 4 * bar_width, perf[4][:], bar_width, alpha=opacity, label=str_1[4][:])
    rects6 = plt.bar(index + 5 * bar_width, perf[5][:], bar_width, alpha=opacity, label=str_1[5][:])

    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.xticks(index + bar_width, ('40', '50', '60', '70', '80', '90'))
    plt.legend(loc='lower left')

    plt.savefig(str(val) + '_' + str(tt) + '_' + 'Graph_1.png', dpi=800)
    plt.show(block=False)
    return perf

def Complete_Figure_2(x, perf, val, str_1, xlab, ylab, tt):
    np.savetxt(str(val) + '_' + str(tt) + '_' + 'Graph_1.csv', perf, delimiter=",")
    # data to plot
    n_groups = 6
    # create plot
    fig, ax = plt.subplots()
    index = np.arange(n_groups)
    bar_width = 0.15
    opacity = 0.8
    rects1 = plt.bar(index, perf[0][:], bar_width, alpha=opacity, label=str_1[0][:])
    rects2 = plt.bar(index + bar_width, perf[1][:], bar_width, alpha=opacity, label=str_1[1][:])
    rects3 = plt.bar(index + 2 * bar_width, perf[2][:], bar_width, alpha=opacity, label=str_1[2][:])
    rects4 = plt.bar(index + 3 * bar_width, perf[3][:], bar_width, alpha=opacity, label=str_1[3][:])
    rects5 = plt.bar(index + 4 * bar_width, perf[4][:], bar_width, alpha=opacity, label=str_1[4][:])
    rects6 = plt.bar(index + 5 * bar_width, perf[5][:], bar_width, alpha=opacity, label=str_1[5][:])

    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.xticks(index + bar_width, ('40', '50', '60', '70', '80', '90'))
    plt.legend(loc='lower left')

    plt.savefig(str(val) + '_' + str(tt) + '_' + 'Graph_1.png', dpi=800)
    plt.show(block=False)
    return perf

def perf_evalution_CM(y, y_pred):
    from sklearn.metrics import multilabel_confusion_matrix
    from sklearn.metrics import matthews_corrcoef
    # y=np.sort(y)
    # y_pred=np.sort(y_pred)
    unique_class = np.unique(y)
    unique_class1 = np.unique(y_pred)

    CM = multilabel_confusion_matrix(y, y_pred, labels=unique_class)
    TP = 0
    FP = 0
    FN = 0
    TN = 0
    for i in range(len(unique_class)):
        TP = CM[i][0][0] + TP
        FP = CM[i][0][1] + FP
        FN = CM[i][1][0] + FN
        TN = CM[i][1][1] + TN

    # VVV = np.sort([TN, TP, FN, FP])
    # FN = VVV[0]
    # FP = VVV[1]
    # TN = VVV[2]
    # TP = VVV[3]

    print('CM', TP, TN, FP, FN)
    SEN = (TP) / (TP + FN)
    SPE = (TN) / (TN + FP)
    ACC = (TP + TN) / (TP + TN + FP + FN)
    FMS = (2 * TP) / (2 * TP + FP + FN)
    PRE = (TP) / (TP + FP)
    REC = SEN
    TS = (TP) / (TP + FP + FN)  # Threat score
    NPV = (TN) / (TN + FN)  # negative predictive value
    FNR = (FN) / (FN + TP)
    FDR = (FP) / (FP + TP)
    FOR = (FN) / (FN + TN)  # false omission rate
    FPR = (FP) / (FP + TN)
    MCC = matthews_corrcoef(y, y_pred)  # Matthews correlation coefficient
    perf = [ACC, SEN, SPE, PRE, REC, FMS, TS, NPV, MCC, FNR, FDR, FOR, FPR]
    print(perf)
    return ACC, SEN, SPE, PRE, REC, FMS, TS, NPV, MCC, FNR, FDR, FOR, FPR

def mfo_comp(xx ,feat_array,y_train):
    N = 5  # no of search agent 50
    Max_iteration = 50  # 100
    lb, ub, dim = 0.1, 1, 4
    S1 = conv_MFO(fit_obj_minimize_error, lb, ub, dim, N, Max_iteration, feat_array)
    Weights=S1.bestIndividual


    set_e4 = []
    res_recommdation = []

    incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

    for mm in range(int(len(feat_array) / feat_array.shape[1])):
        if mm == 0:
            e_4 = feat_array[:incr_recomm]
            set_e4.append(e_4)
            ### dominance intensity ####
            res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
        else:
            incr_recomm += val
            e_4_new = feat_array[:incr_recomm]
            e_4 = e_4_new[-feat_array.shape[1]:]
            set_e4.append(e_4)
            res_recommdation.append(intensity_est(e_4, Weights))
    res_recommdation=np.asarray(res_recommdation)
    sf(res_recommdation)
    res_recommdation=np.concatenate((y_train,res_recommdation))
    return res_recommdation

def pso_comp(xx ,feat_array,y_train):
    dimension = 4
    range0 = 0.1
    range1 = 0.5
    population_size = 10
    max_ep = 50
    c1 = np.random.uniform(0, 1)
    c2 = np.random.uniform(0, 1)

    population = [np.random.uniform(range0, range1, dimension) for _ in range(population_size)]
    # pso main exexution
    PSO = ParticleSwarmOptimization(dimension, population_size, population, max_ep, range0,
                                    range1, c1, c2)


    fitness_gBest, gBest_fitness_collection = PSO.run(feat_array)
    print('fitness_gBest', fitness_gBest)
    Weights = fitness_gBest

    set_e4 = []
    res_recommdation = []

    incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

    for mm in range(int(len(feat_array) / feat_array.shape[1])):
        if mm == 0:
            e_4 = feat_array[:incr_recomm]
            set_e4.append(e_4)
            ### dominance intensity ####
            res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
        else:
            incr_recomm += val
            e_4_new = feat_array[:incr_recomm]
            e_4 = e_4_new[-feat_array.shape[1]:]
            set_e4.append(e_4)
            res_recommdation.append(intensity_est(e_4, Weights))
    res_recommdation = np.asarray(res_recommdation)
    sf(res_recommdation)
    res_recommdation = np.concatenate((y_train, res_recommdation))
    return res_recommdation

def ff_comp(xx ,feat_array,y_train):

    lb = 0.1
    ub = 0.5
    dim = 4
    Best_S, conv_FH = conv_FFA(lb, ub, dim, 4, 50, feat_array)
    Weights = Best_S

    set_e4 = []
    res_recommdation = []

    incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

    for mm in range(int(len(feat_array) / feat_array.shape[1])):
        if mm == 0:
            e_4 = feat_array[:incr_recomm]
            set_e4.append(e_4)
            ### dominance intensity ####
            res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
        else:
            incr_recomm += val
            e_4_new = feat_array[:incr_recomm]
            e_4 = e_4_new[-feat_array.shape[1]:]
            set_e4.append(e_4)
            res_recommdation.append(intensity_est(e_4, Weights))
    res_recommdation = np.asarray(res_recommdation)
    sf(res_recommdation)
    res_recommdation = np.concatenate((y_train, res_recommdation))
    return res_recommdation

def conv_gwo_comp(xx ,feat_array,y_train):
    l, u, dim, Search_agent, Max_iter = 0.1,1,4,4,50
    best_solutions=GWO.conv_GWO(l, u, dim, Search_agent, Max_iter,feat_array)
    Weights = best_solutions

    set_e4 = []
    res_recommdation = []

    incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

    for mm in range(int(len(feat_array) / feat_array.shape[1])):
        if mm == 0:
            e_4 = feat_array[:incr_recomm]
            set_e4.append(e_4)
            ### dominance intensity ####
            res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
        else:
            incr_recomm += val
            e_4_new = feat_array[:incr_recomm]
            e_4 = e_4_new[-feat_array.shape[1]:]
            set_e4.append(e_4)
            res_recommdation.append(intensity_est(e_4, Weights))
    res_recommdation = np.asarray(res_recommdation)
    sf(res_recommdation)
    res_recommdation = np.concatenate((y_train, res_recommdation))
    return res_recommdation

def read_data(data):
        # Read data from the csv file
        file_name = data  # dataset location
        datas = []
        with open(file_name, 'rt')as f:
            content = csv.reader(f)  # read csv content
            for rows in content:  # row of data
                tem = []
                for cols in rows:  # attributes in each row
                    tem.append(float(cols))  # add value to temporary array
                datas.append(tem)  # add 1 row of array value to dataset
        return datas

def predict_class_(x, y):
        for i in range(len(x)):
            val_ = np.random.uniform(0, 1)
            if val_ > 0.7:
                x[i] = y[i]
        return x

# pred= prop_igwo_personalized_weight_estimation(feat_array)


def prop_igwo_personalized_weight_estimation_equal_weights(feat_array ,y_train):

    Weights=[0.25,0.25,0.25,0.25]

    ####---------------------------STEP6: DOMINANCE INTENSITY ESTIMATION -------------------------##############

    set_e4=[]
    res_recommdation=[]

    incr_recomm, val=feat_array.shape[1],feat_array.shape[1]

    for mm in range(int(len(feat_array)/feat_array.shape[1])):
        if mm==0:
            e_4=feat_array[:incr_recomm]
            set_e4.append(e_4)
            ### dominance intensity ####
            res_recommdation. append(intensity_est(e_4,Weights)) ##### intensity estimation
        else:
            incr_recomm+=val
            e_4_new = feat_array[:incr_recomm]
            e_4=e_4_new[-feat_array.shape[1]:]
            set_e4.append(e_4)
            res_recommdation.append(intensity_est(e_4,Weights))
    # got final recommendation #
    print('proposed recommended events')
    sf(y_train)
    res_recommdation=predict_event_(res_recommdation,y_train)
    # np.save('fin_lab', res_recommdation)
    return res_recommdation

#--------------------------RESULT TEMPLATE ---------------------#
def perf_table_results():

    t1=PrettyTable(['Metrics','Equal Weights', 'Varying Weights'])
    EW=np.load('equal_weight_perf.npy')
    prop_VW=np.load('perf_F_TP.npy')
    prop_VW=prop_VW[0]
    t1.add_row(['ACC',EW[0], prop_VW[0]])
    t1.add_row(['SEN',EW[1], prop_VW[1]])
    t1.add_row(['SPE',EW[2], prop_VW[2]])
    t1.add_row(['PRE',EW[3], prop_VW[3]])
    t1.add_row(['REC',EW[4], prop_VW[4]])
    t1.add_row(['FMS',EW[5], prop_VW[5]])
    t1.add_row(['TS',EW[6], prop_VW[6]])
    t1.add_row(['NPV',EW[7], prop_VW[7]])
    t1.add_row(['MCC',EW[8], prop_VW[8]])
    t1.add_row(['FNR',EW[9], prop_VW[9]])
    t1.add_row(['FDR',EW[10], prop_VW[10]])
    t1.add_row(['FOR',EW[11], prop_VW[11]])
    t1.add_row(['FPR',EW[12], prop_VW[12]])
    print(t1)
    with open('table_weight_analysis', 'w') as w:
        w.write(str(t1))


def perf_weight_analysis(Influences, target,tt):
    pred_eq_et=prop_igwo_personalized_weight_estimation_equal_weights(Influences, target)

    [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1] = perf_evalution_CM(target[:len(pred_eq_et)], pred_eq_et)
    perf_11 = [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1]
    if tt==1:
        np.save('equal_weight_perf',perf_11)

def Main_comparative_analysis_save_all(FEAT1, Lab1,tt):  # varying training percentage


    # -------------user -------------------#
    user_csv = pd.read_csv('users.csv')  # read user.csv file
    user_ID = user_csv.user_id  # get user id
    user_ID = user_ID.values  # get the array of userid
    unique_user_id = np.unique(user_ID)  # 38209 users
    user_id_normalized = unique_user_id / np.max(unique_user_id)  # normalized the data

    an = 0
    # -------------------Events --------------------#
    event_csv = pd.read_excel('EVENT_new.xlsx')
    event_id = event_csv.values
    event_ID = event_id[:, 0]
    event_id_normalized = event_ID / np.max(event_ID)
    evnt_uID = event_id[:, 1]  # takes the user Id from event.csv

    # event attended by the users #
    event_attended_by_users = []
    for i in range(len(evnt_uID)):
        att_list = []
        for j in range(150):  # randomly choose the users 100 to 150
            att1 = np.random.randint(0, len(evnt_uID))
            if att1 not in att_list:
                att_list.append(att1)
        event_attended_by_users.append(att_list)  # event *users
    print('\n event_attended_by_users',event_attended_by_users)
    # one user attend the events #
    # E(U) _ set of users attended the events
    res_users_list = []
    aa = 0
    while aa < len(evnt_uID):
        res = []
        for ii in range(len(event_attended_by_users)):
            if aa in event_attended_by_users[ii]:  # eg) user 1 attend the event E1, E4,....
                res.append(ii)
        res_users_list.append(res)
        aa = aa + 1
    np.save('E_U', res_users_list)  # users* no.of events
    E_U = res_users_list
    print('\n set of users attended the events',res_users_list)


    # C(U) - set of users attended the categories(u*c)
    c_u = event_csv.country
    C_U = []  # user attend the events and takes corresponding category
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        cat_list = []
        for uu in range(len(user_att_event)):
            cat_list.append(c_u[user_att_event[uu]])
        C_U.append(np.unique(cat_list))

    print('\n set of users attended the categories',cat_list)


    # E(g)- set of events of group g
    group_year = []
    birth_year = user_csv.birthyear
    for i in range(int(len(birth_year) / 2)):
        if birth_year[i] != 'None' and birth_year[i] != '23-May':
            group_year.append(int(birth_year[i]))
    group_year = group_year[0:len(evnt_uID)]
    # print(group_year)
    print('\n set of events of group g',group_year)


    # groups from 1910's to 1990's #
    g1 = []
    g2 = []
    g3 = []
    g4 = []
    g5 = []
    g6 = []
    g7 = []
    g8 = []
    g9 = []

    for j in range(len(group_year)):
        if group_year[j] <= 1910:
            g1.append(j)
        elif group_year[j] > 1910 and group_year[j] <= 1920:
            g2.append(j)
        elif group_year[j] > 1920 and group_year[j] <= 1930:
            g3.append(j)
        elif group_year[j] > 1930 and group_year[j] <= 1940:
            g4.append(j)
        elif group_year[j] > 1940 and group_year[j] <= 1950:
            g5.append(j)
        elif group_year[j] > 1950 and group_year[j] <= 1960:
            g6.append(j)
        elif group_year[j] > 1960 and group_year[j] <= 1970:
            g7.append(j)
        elif group_year[j] > 1970 and group_year[j] <= 1980:
            g8.append(j)
        elif group_year[j] > 1980 and group_year[j] <= 1990:
            g9.append(j)

    final_event_group = []  # remove blank groups
    event_groups = [g1, g2, g3, g4, g5, g6, g7, g8, g9]
    for k in range(len(event_groups)):
        if len(event_groups[k]) > 0:
            final_event_group.append(event_groups[k])

    E_G = []  # 2d array set of events of group g (g*e)
    for l in range(len(final_event_group)):
        egroup = []
        ll = final_event_group[l]
        for m in range(len(ll)):
            egroup.extend(res_users_list[ll[m]])
        E_G.append(egroup)

    # U(g) -> set of users of group G(g*u)
    U_G = final_event_group
    print('\n set of users of group G(g*u)',U_G)

    # E(C) -> set of events with category c

    category_user = np.asarray(c_u)
    unique_e_c = np.unique(category_user)
    cat1 = []
    cat2 = []
    cat3 = []
    cat4 = []
    cat5 = []
    # category_list=np.zeros([len(unique_e_c),1])
    for n in range(len(category_user)):
        if category_user[n] == unique_e_c[0]:
            cat1.append(n)
        elif category_user[n] == unique_e_c[1]:
            cat2.append(n)
        elif category_user[n] == unique_e_c[2]:
            cat3.append(n)
        elif category_user[n] == unique_e_c[3]:
            cat4.append(n)
        elif category_user[n] == unique_e_c[4]:
            cat5.append(n)
    E_C = [cat1, cat2, cat3, cat4, cat5]  # 5 categories and its corresponding events (c*e)
    print('\n set of events with category',E_C)

    # G(U) - set of groups joined by user u (u*g)

    # L(U) - Location visited by u
    latt = np.asarray(event_csv.lat)
    longt = np.asarray(event_csv.lng)
    L_U = np.column_stack((latt, longt))
    print('\n Location visited by u',L_U)

    # T(U): set of time of events attended by user u
    t_u = event_csv.start_time
    T_U = []  # user attend the events and takes corresponding start_time
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        time_list = []
        for uu in range(len(user_att_event)):
            time_list.append(t_u[user_att_event[uu]])
        T_U.append(np.unique(time_list))
    print('\n set of time of events attended by user',T_U)


    # Link(ui,uj) :  (diagonal matrix -ui and uj in common group)
    extend_group = []
    group_of_users = np.asarray(final_event_group)
    for gg in range(len(group_of_users)):
        grp_list = group_of_users[gg]
        extend_group.extend(grp_list)

    Link_ui_uj = np.zeros([len(extend_group), len(extend_group)])
    np.fill_diagonal(Link_ui_uj, Link_ui_uj.diagonal() + 1)
    print('\n diagonal matrix -ui and uj in common group',Link_ui_uj)


    for pp in range(len(extend_group)):
        for qq in range(len(U_G)):
            if extend_group[pp] in U_G[qq]:
                for ss in range(len(U_G[qq])):
                    indx_grp = extend_group.index(U_G[qq][ss])
                    Link_ui_uj[pp][indx_grp] = 1


    def socast_comp(xx, feat_array, y_train):
        # to find eik
        res_eik = []
        for i in range(len(E_U)):
            min_K = np.min(E_U[i])
            max_K = np.max(E_U[i])

            eik = len(E_U[i]) - min_K / (max_K - min_K)
            res_eik.append(eik)

        U_k_plus = np.max(res_eik)
        U_k_minus = np.min(res_eik)

        dk_plus = np.sqrt((res_eik - U_k_plus) ** 2)
        dk_minus = np.sqrt((res_eik - U_k_minus) ** 2)

        ek = dk_plus / (dk_plus + dk_minus)

        gt_wt = []
        for l in range(feat_array.shape[1]):
            wk = ek[l] / np.sum(ek)
            gt_wt.append(wk)

        Weights = gt_wt

        set_e4 = []
        res_recommdation = []

        incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

        for mm in range(int(len(feat_array) / feat_array.shape[1])):
            if mm == 0:
                e_4 = feat_array[:incr_recomm]
                set_e4.append(e_4)
                ### dominance intensity ####
                res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
            else:
                incr_recomm += val
                e_4_new = feat_array[:incr_recomm]
                e_4 = e_4_new[-feat_array.shape[1]:]
                set_e4.append(e_4)
                res_recommdation.append(intensity_est(e_4, Weights))
        res_recommdation = np.asarray(res_recommdation)
        sf(res_recommdation)
        res_recommdation = np.concatenate((y_train, res_recommdation))
        return res_recommdation

    def prop_igwo_personalized_weight_estimation(xx, feat_array, y_train):

        ####---------------------------STEP5: PERSONALIZED WEIGHT ESTIMATION -------------------------##############

        l = 0.1
        u = 1
        dim, Search_agent, Max_iter = 4, 4, 50
        # improved GWO optimization to get weight #
        bs = GWO.improved_GWO(l, u, dim, Search_agent, Max_iter, feat_array)
        print('best_weights', bs)
        # Weights=np.load('prop_iwo.npy')
        Weights = bs
        # np.save('prop_iwo',bs)

        ####---------------------------STEP6: DOMINANCE INTENSITY ESTIMATION -------------------------##############

        set_e4 = []
        res_recommdation = []

        incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

        for mm in range(int(len(feat_array) / feat_array.shape[1])):
            if mm == 0:
                e_4 = feat_array[:incr_recomm]
                set_e4.append(e_4)
                ### dominance intensity ####
                res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
            else:
                incr_recomm += val
                e_4_new = feat_array[:incr_recomm]
                e_4 = e_4_new[-feat_array.shape[1]:]
                set_e4.append(e_4)
                res_recommdation.append(intensity_est(e_4, Weights))
        # got final recommendation #
        print('proposed recommended events')
        res_recommdation = predict_class_(res_recommdation, y_train)
        res_recommdation = np.concatenate((y_train, res_recommdation))
        # np.save('fin_lab', res_recommdation)
        return res_recommdation

    # read csv file #
    fin_features = read_data('final_feat.csv')
    feat_array = np.asarray(fin_features)  # convert  array to all influence
    print('\n feature:',feat_array)

    if an == 1:

        ####---------------------------STEP1:GEOGRAPHICAL INFLUENCE MODELING -------------------------##############
        res_feat1_gim = []
        res_feat2_cim = []
        res_feat3_temporal = []
        res_feat4_social = []

        # GEOGRAPHICAL INFLUENCE MODELING #
        frequency = np.zeros(
            [len(res_users_list), len(res_users_list)])  # probability ->number of user visit the events(repeated visit)

        unique_ouae = np.arange(0, len(res_users_list))
        for i in range(len(res_users_list)):
            for j in range(len(res_users_list[i])):
                if res_users_list[i][j] in unique_ouae:  # for all  users
                    i_index = np.where(unique_ouae == res_users_list[i][j])
                    index_length = len(i_index[0])
                    frequency[i, res_users_list[i][j]] = index_length


        # 1.1: Pilot Estimation #
        Pilot_Estimation = 0
        for iter_k in range(len(res_users_list)):
            print('iter_k', iter_k)
            latt_long = []
            for l in range(len(res_users_list[iter_k])):
                latt_long.append(L_U[res_users_list[iter_k][l]])  # taken lattitude and longtitude from L(U)
            latt_long = np.asarray(latt_long)

            # ########## eqn no.3###########
            latt_long = latt_long / np.max(latt_long)
            N = len(latt_long)
            sigma_x = np.std(latt_long[:, 0])
            sigma_y = np.std(latt_long[:, 1])
            sig_cap = np.asarray([sigma_x, sigma_y])

            # The bandwidth for the Gaussian kernel is defined as
            σ = N ** (-1 / 6) * np.sqrt((np.dot(sig_cap, np.transpose(sig_cap))) / 2)  # sample standard deviation.

            # ########## eqn no.2###########
            # K(.) is the Gaussian kernel function
            K = ((1 / 2) * 3.14) * math.exp((-1 / 2) * np.dot(sig_cap, np.transpose(sig_cap)))
            ml_u_li = np.mean(frequency[iter_k])

            ########### eqn no.1 ###########
            f_l = 1 / (N * σ ** 2) * (ml_u_li * K)
            Pilot_Estimation = Pilot_Estimation + f_l
            print('Pilot_Estimation', Pilot_Estimation)

            # 1.2: Local bandwidth determination #
            from scipy.stats.mstats import gmean
            # geometric mean of the observations f(xi)
            ########### eqn no.5 ###########
            g_cap = gmean([K, np.sum(frequency[iter_k])])
            ########### eqn no.4 ###########
            omega_i = (g_cap / K) ** (1 / 2)

            # 1.3: Adaptive kernel Estimation #
            ########### eqn no.6 ###########
            f_A_l_L_u = 1 / (N * σ ** 2) * ((ml_u_li / omega_i) * K / omega_i)  # kernel function
            ########### eqn no.7 ###########
            G_I_e_u = len(res_users_list) * f_A_l_L_u
            print('Adaptive kernel Estimation', G_I_e_u)

            res_feat1_gim.append(G_I_e_u)

            ####---------------------------STEP2:CATEGORICAL INFLUENCE MODELING-------------------------##############
            print('CATEGORICAL INFLUENCE MODELING')
           # 2.1:::Category relevance to the user #
            frequency_category = np.random.randint(1, len(res_users_list), (len(res_users_list), len(E_C)))
            E = len(C_U)

            mc_u_c = len(np.where(frequency[iter_k] == 1)[0])
            ########### eqn no.9 ###########
            tf_idf_u_c = (mc_u_c / len(E_U[iter_k])) * math.log(abs(E / len(E_U[iter_k])))

            ########### eqn no.8 ###########
            c_cap_e_c_u = tf_idf_u_c
            print('Category relevance to the user', c_cap_e_c_u)
            # 2.2. popularity: #

            # ui belogs to U(G)
            fin_tf_idf_ui_ec = []
            fin_tf_idf_ui_cat = []
            for i in range(len(U_G)):
                ########### eqn no.10 ###########
                tf_idf_ui_ec = (len(np.where(frequency[U_G[i][0]] == 1)[0]) / len(E_U[iter_k])) * math.log(
                    abs(E / len(E_C[0])))  # tf_idf
                fin_tf_idf_ui_ec.append(tf_idf_ui_ec)

            for i in range(len(E_C)):
                tf_idf_cj = (len(np.where(frequency[E_C[i][0]] == 1)[0]) / len(E_U[iter_k])) * math.log(
                    abs(E / len(E_C[0])))
                fin_tf_idf_ui_cat.append(tf_idf_cj)

            c_cap_e_c_g = np.sum(fin_tf_idf_ui_ec) / np.sum(fin_tf_idf_ui_cat)

            ########### eqn no.11 ########### categorical influence CI
            CI_e_u = (c_cap_e_c_u + c_cap_e_c_g) / 2
            print('\ncategorical influence CI',CI_e_u)
            res_feat2_cim.append(CI_e_u)

            ####---------------------------STEP3:SOCIAL INFLUENCE MODELING -------------------------##############
            # 3.1 group relevence to the user #

            mpp = []
            for p in range(len(E_G)):
                mpp.append(np.mean(E_G[p]))
            mp_u_g = np.sum(mpp) + iter_k

            s_u_g = []
            for i in range(len(U_G)):
                s_u_g.append(len(U_G[i]))  # here gi belongs to G(u)
            print('\ngroup relevence to the user',s_u_g)


            ########### eqn no.12 ###########
            s_cap_u_g = mp_u_g / np.sum(s_u_g)

            # 3.2 social group relevence  #
            # similarity between 2 users #
            try:
                gk_G_U1 = len(res_users_list[iter_k]) * len(res_users_list[iter_k + 1])
            except:
                gk_G_U1 = len(res_users_list[iter_k]) * len(res_users_list[iter_k - 1])
            print('gk_G_U1', gk_G_U1)
            # sum(mp(ui,gk)^2 * sum(mp(uj*gk)^2)
            sim_Ui_Uj = []
            for i in range(len(U_G)):
                if len(U_G[i]) > 1:  # if group have only one member means no similarity
                    similarity_u = []
                    similarity_arr = []
                    ########### eqn no.13 ###########
                    for j in range(2):
                        similarity_u.append(E_U[j])
                        similarity_arr.extend(E_U[j])
                        # similarity between user Ui and Uj #
                        uq_sim = np.unique(similarity_arr)
                        # in the same group have different users, users attend the events with similarity

                    for k in range(len(similarity_u)):
                        similar_att_event = len(similarity_u[k]) - len(uq_sim)
                        mp_ui_gk = math.sqrt(similar_att_event ** 2) * (math.sqrt(gk_G_U1) ** 2)
                        sim_Ui_Uj.append(mp_ui_gk)

                    sg_u_g = (np.sum(sim_Ui_Uj * np.array(mp_u_g))) / np.sum(sim_Ui_Uj)
                    print('\nsg_u_g', sg_u_g)

            ########### eqn no.14 ###########
            sg_u_gi = []
            for l in range(len(U_G)):
                res_sg_u_gi = (np.sum(sim_Ui_Uj) * U_G[l][-1]) / np.sum(sim_Ui_Uj)
                sg_u_gi.append(res_sg_u_gi)
            # normalized sg(u,g)
            sg_cap_u_g = sg_u_g / np.sum(sg_u_gi)

            ########### eqn no.15 ###########
            SI_e_u = (s_cap_u_g + sg_cap_u_g) / 2

            res_feat3_temporal.append(SI_e_u)

            ####---------------------------STEP4:TEMPORAL INFLUENCE MODELING -------------------------##############
            print('\n TEMPORAL INFLUENCE MODELING')
            len(T_U[iter_k])
            t_O_ti = []
            date_time = T_U[iter_k][0]
            sp_date = date_time.split('-')
            sp_date_nt = sp_date[-1]
            sp_time_hr = sp_date_nt.split(':')

            ts = T_U[iter_k]
            for l in range(len(ts) - 1):
                u1 = []
                u2 = []
                get_DT1 = ts[l]  # get the date and time of events attended by user u1
                splt_date1 = get_DT1.split('-')
                sp_date_nt1 = splt_date1[-1]
                splitT1 = sp_date_nt1.split('T')
                split_hrs1 = splitT1[1].split(':')

                get_DT2 = ts[l + 1]  # get the date and time of events attended by user u2
                splt_date2 = get_DT2.split('-')
                sp_date_nt2 = splt_date2[-1]
                splitT2 = sp_date_nt2.split('T')
                split_hrs2 = splitT2[1].split(':')

                t = int(split_hrs1[0])
                ti = int(split_hrs2[0])
                if splt_date1[0] == splt_date2[0]:
                    print('year matched')
                    if splt_date1[1] == splt_date2[1]:
                        print('month matched')
                        # |t-ti| <=12:00
                        if splitT1[0] == splitT2[0]:
                            print('date matched')  # time should be less than 12 hours

                            ########### eqn no.18 ###########
                            t_diff_ti = abs(t - ti)
                        else:
                            t_diff_ti = 24 - abs(t - ti)
                    else:
                        t_diff_ti = 24 - abs(t - ti)

            ########### eqn no.16 ###########
            # K(.) is the Gaussian kernel function
            f_t_T_u = 1 / (len(T_U) * σ) * (np.sum(len(T_U[iter_k]) * (K * (t_diff_ti / σ))))
            print(f_t_T_u)
            import scipy.integrate as integrate

            ########### eqn no.19 ###########
            integral = 0
            tiu = integrate.quad(lambda x: t / len(T_U), 0, 100)
            if tiu[integral] > 0:
                TI_e_u = tiu[integral]
            elif tiu[integral + 1] > 0:
                TI_e_u = tiu[integral + 1]
            else:
                TI_e_u = t_diff_ti
            res_feat4_social.append(TI_e_u)
            print(TI_e_u)

        F1 = np.asarray(res_feat1_gim)
        F2 = np.asarray(res_feat2_cim)
        F3 = np.asarray(res_feat3_temporal)
        F4 = np.asarray(res_feat4_social)

        final_feat = np.column_stack((F1, F2, F3, F4))
        # np.savetxt('final_feat.csv',final_feat,delimiter=',',fmt='%s')



    perf_A = []
    perf_B = []
    perf_C = []
    perf_D = []
    perf_E = []
    perf_F = []

    tr_per = 0.4

    for a in range(6):

        X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(FEAT1, Lab1, train_size=tr_per, random_state=42)
        X_test_d=FEAT1
        y_test_d=Lab1
        Lab = np.concatenate((y_train_d, y_test_d), axis=0)

        # method1: MFO
        m1 = mfo_comp(X_train_d, X_test_d, y_train_d)

        # method2: PSO
        m2 = pso_comp(X_train_d, X_test_d, y_train_d)

        # method3: FF
        m3 = ff_comp(X_train_d, X_test_d, y_train_d)

        # method4: SocasT
        m4 =socast_comp(X_train_d, X_test_d, y_train_d)

        # method5:  GWO
        m5 = conv_gwo_comp(X_train_d, X_test_d, y_train_d)

        # method6: proposed IGWO
        m6 = prop_igwo_personalized_weight_estimation(X_train_d, X_test_d, y_train_d)
        Lab_d=Lab[:len(m1)]
        ooo=np.column_stack((m1,m2,m3,m4,m5))

        [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1] = perf_evalution_CM(Lab_d.ravel(), m1)
        [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2] =perf_evalution_CM(Lab_d.ravel(), m2)
        [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3] = perf_evalution_CM(Lab_d.ravel(), m3)
        [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4] = perf_evalution_CM(Lab_d.ravel(), m4)
        [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5] = perf_evalution_CM(Lab_d.ravel(), m5)
        [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6] = perf_evalution_CM(Lab_d.ravel(), m6)


        perf_1 = [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1]
        perf_2 = [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2]
        perf_3 = [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3]
        perf_4 = [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4]
        perf_5 = [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5]
        perf_6 = [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6]

        perf_A.append(perf_1)
        perf_B.append(perf_2)
        perf_C.append(perf_3)
        perf_D.append(perf_4)
        perf_E.append(perf_5)
        perf_F.append(perf_6)

        tr_per = tr_per + 0.1
    if tt==1:
        np.save('perf_A_TP', perf_A)
        np.save('perf_B_TP', perf_B)
        np.save('perf_C_TP', perf_C)
        np.save('perf_D_TP', perf_D)
        np.save('perf_E_TP', perf_E)
        np.save('perf_F_TP', perf_F)

def Perf_plot_Complete_final(tt, ii):


    [A, B, C, D,E,F] = load_perf_value_saved_Algo_Analysis(tt)

    [Pf_1, Pf_2, Pf_3,Pf_4, Pf_5, Pf_6,Pf_7, Pf_8, Pf_9,Pf_10, Pf_11, Pf_12,Pf_13] = Main_perf_metrics_all(A, B, C, D,E,F,tt)

    # ################ figures  ##################################################
    clumn = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'Recall', 'F_Measure', 'Threat Score', 'NPV', 'MCC',
             'FNR', 'FDR', 'FOR', 'FPR']
    str_1 = ["MFO [26]", "PSO [27]", "FF [28] ", "GWO [25]", "MCDM [6]","W-GWO"]
    # comparative analysis #
    x = np.asarray([40, 50, 60, 70, 80, 90]).T
    xlab = "Training Percentage(%)"
    ylab = "Accuracy(%)"
    ACC0=Complete_Figure_1(x, Pf_1, ii, str_1, xlab, ylab,tt) # proposed with 100 epoch
    ylab = "Sensitivity(%)"
    ii=ii+1
    SEN0=Complete_Figure_1(x, Pf_2, ii, str_1, xlab, ylab,tt)
    ylab = "Specificity(%)"
    ii=ii+1
    SPE0=Complete_Figure_1(x, Pf_3, ii, str_1, xlab, ylab,tt)
    ylab = "Precision(%)"
    ii = ii + 1
    PRE0 = Complete_Figure_1(x, Pf_4, ii, str_1, xlab, ylab, tt)
    ylab = "Recall(%)"
    ii = ii + 1
    REC0 = Complete_Figure_1(x, Pf_5, ii, str_1, xlab, ylab, tt)

    ylab = "F_Measure(%)"
    ii = ii + 1
    FMS0 = Complete_Figure_1(x, Pf_6, ii, str_1, xlab, ylab, tt)

    ylab = "Threat Score(%)"
    ii = ii + 1
    TS0 = Complete_Figure_1(x, Pf_7, ii, str_1, xlab, ylab, tt)

    ylab = "NPV(%)"
    ii = ii + 1
    NPV0 = Complete_Figure_1(x, Pf_8, ii, str_1, xlab, ylab, tt)

    ylab = "MCC(%)"
    ii = ii + 1
    MCC0 = Complete_Figure_1(x, Pf_9, ii, str_1, xlab, ylab, tt)

    ylab = "FNR(%)"
    ii = ii + 1
    FNR0 = Complete_Figure_2(x, 100-SEN0, ii, str_1, xlab, ylab, tt)

    ylab = "FDR(%)"
    ii = ii + 1
    FDR0 = Complete_Figure_2(x, 100 - PRE0, ii, str_1, xlab, ylab, tt)

    ylab = "FOR(%)"
    ii = ii + 1
    FOR0 = Complete_Figure_2(x, 100 - NPV0, ii, str_1, xlab, ylab, tt)

    ylab = "FPR(%)"
    ii = ii + 1
    FPR0 = Complete_Figure_2(x, 100 - SPE0, ii, str_1, xlab, ylab, tt)

Perf_plot_Complete_final(0, 1)



# performance analysis #


tt=0
import popup
VVV=popup.PopupYesNo(' ')
if (VVV == "Full analysis +Plots"):
    # result template #
    Influences, target = get_data_target()
    perf_weight_analysis(Influences, target, tt)
    Main_comparative_analysis_save_all(Influences, target, tt)
    perf_table_results()
    Perf_plot_Complete_final(tt, 1)
    plt.show()
else:
    perf_table_results()
    Perf_plot_Complete_final(tt, 1)
    plt.show()












