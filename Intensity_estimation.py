import numpy as np

# w=[0.21,0.47,0.17,0.15]
# A=np.array([[0.1623,0.0423,0.3295,0.3860],[0.4935,0.9604,0.7571,0.3049],[0.2786,0.5430,0.4752,0.1560],[0.5891,0.3272,0.7565,0.4162]])

def intensity_est(A,w):
    # To find dominance Messures #

    tmp_next=1
    min_val=[]
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            row_weight = []
            # get the row weight
            rr1=A[i] # take each row of events
            rr2=A[j]
            for k in range(len(rr1)):
                row_weight.append(w[k] * (rr1[k] - rr2[k])) # paired dominance
            min_val.append(np.min(row_weight)) # find the minimum value of that weight

    # Dominance Matrix #
    PM_ij=np.array(min_val).reshape(A.shape)
    print('PM_ij',PM_ij)



    # We  find the dominating indices #Qi+> and Qi+<

    Qi_plus_greater=[]
    Qi_plus_lesser=[]
    Qi_minus_greater=[]
    Qi_minus_lesser=[]

    #row wise positive and negative check #
    for i in range(len(PM_ij)):
        event_check=PM_ij[i]
        pos=0
        neg=0
        for j in range(len(event_check)):
            if event_check[j] >0:
                pos=pos+event_check[j]
            else:
                neg=neg+event_check[j]
        ########### eqn no.24 ###########
        Qi_plus_greater.append(pos)
        ########### eqn no.25 ###########
        Qi_plus_lesser.append(neg)

    #dominated  indices #Qi-> and Qi-<
    for i in range(PM_ij.shape[1]):
        event_check=PM_ij[:,i]
        pos=0
        neg=0
        # column wise positive and negative check #
        for j in range(len(event_check)):
            if event_check[j] >0:
                pos=pos+event_check[j]
            else:
                neg=neg+event_check[j]

        ########### eqn no.27 ###########
        Qi_minus_greater.append(pos)
        ########### eqn no.28 ###########
        Qi_minus_lesser.append(neg)


    # to find the dominance intensity for each candidate event #
    Ii_plus=[]
    Ii_minus=[]
    for p in range(PM_ij.shape[1]):
        # Ii+=Qi+>/Qi+> - Qi+<
        Ii_pos_val=Qi_plus_greater[p]/(Qi_plus_greater[p] - Qi_plus_lesser[p])
        # Ii-=Qi->/Qi-> - Qi-<
        Ii_neg_val=Qi_minus_greater[p]/(Qi_minus_greater[p] - Qi_minus_lesser[p])
        ########### eqn no.23, eqn_no.26 ###########
        Ii_plus.append(Ii_pos_val)
        Ii_minus.append(Ii_neg_val)


    #Overall dominance intensity #
    #Di = Ii+ - Ii-
    Ii_plus=np.array(Ii_plus)
    Ii_minus=np.array(Ii_minus)
    Di=Ii_plus-Ii_minus

    # final recommendation #
    # sort D in Decreasing order and recommend top_k_events #
    recommend_E=np.sort(Di)[::-1]

    final_recommendation=[]
    for f in range(len(recommend_E)):
        lll=np.where(recommend_E[f]==Di)
        final_recommendation.append(lll[0][0])  # got recommended events

    return  final_recommendation[0]




# tmp_next=1
# for i in range(A.shape[0]-1):
#     row_weight = []
#     for j in range(A.shape[1]):
#         row_weight.append(w[j]*(A[i][j]- A[i+1][j]))
#         print(A[i][j], A[i+1][j])
#     min_wt=min(row_weight)
#     print('min_wt',min_wt)
#     PM_ij[i][tmp_next]=min_wt
#     tmp_next+=1
# # print('PM_ij',PM_ij)
