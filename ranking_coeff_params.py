# threshold to account for numeric errors in monotonicity_requirement
monotonicity_epsilon = 10 ** (-12)


# threshold to consider V_left = V * (1 + gamma_bar) / 2
fvr_epsilon = 10 ** (-7)



max_ranking_length = {'spearman': 40000, 'kendall': 10000}

wtype_to_n_0_list = {'1': [0], '2': [0, 1, 2]}



opt_deg_dic = {'gamma': {'spearman': {'add': {'1': {'0': 3}, '2': {'0': 3, '1': 4, '2': 4}},
   'mult': {'1': {'0': 2}, '2': {'0': 5, '1': 5, '2': 4}}},
  'kendall': {'add': {'1': {'0': 3}, '2': {'0': 5, '1': 4, '2': 4}},
   'mult': {'1': {'0': 3}, '2': {'0': 3, '1': 3, '2': 3}}}},
 'V': {'spearman': {'add': {'1': {'0': 4}, '2': {'0': 2, '1': 3, '2': 3}},
   'mult': {'1': {'0': 3}, '2': {'0': 4, '1': 4, '2': 4}}},
  'kendall': {'add': {'1': {'0': 3}, '2': {'0': 4, '1': 3, '2': 4}},
   'mult': {'1': {'0': 3}, '2': {'0': 2, '1': 3, '2': 3}}}},
 'V_left': {'spearman': {'add': {'1': {'0': 4}, '2': {'0': 3, '1': 2, '2': 2}},
   'mult': {'1': {'0': 4}, '2': {'0': 3, '1': 2, '2': 3}}},
  'kendall': {'add': {'1': {'0': 4}, '2': {'0': 1, '1': 2, '2': 2}},
   'mult': {'1': {'0': 4}, '2': {'0': 3, '1': 3, '2': 4}}}}}




