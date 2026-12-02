import pandas as pd
import ast

import random
from collections import defaultdict
import gurobipy as gp
from gurobipy import GRB

def safe_eval(x):
    try:
        return ast.literal_eval(x)
    except:
        return x
    
# Run optimization to allocate nudges given per-program capacity constraints
def optimize_for_recs(recommendation_data, objective_fxn, max_num_nudges, mip_gap=0.05, run_silently=False, counterfactual=False):
    if counterfactual:
        inventory_col_name = 'counterfactual_sampled_t1_inventory'
    else:
        inventory_col_name = 'sampled_t1_inventory'
    
    students = recommendation_data.index.tolist()
    programs = max_num_nudges['code'].tolist()
    students_with_inventory = recommendation_data[recommendation_data[inventory_col_name].apply(lambda x: len(x) > 0)].index.tolist()
    
### Dictionaries of students <-> inventories ###
    inventory_dict = defaultdict(list)
    for s in students:
        inventory_dict[s] = [p for p in recommendation_data.loc[s][inventory_col_name] if ((p in programs))]
    
    nudged_students_dict = defaultdict(list)
    for s in students:
        for p in inventory_dict[s]:
            nudged_students_dict[p].append(s)
    
### MODEL ###
    model = gp.Model('recommendation')
    
    # VAR: indicator for each student, program pair #
    x = {}
    for s in students:
        for p in inventory_dict[s]:
            x[s, p] = model.addVar(vtype=GRB.BINARY, name=f'x_{s}_{p}')
    
    model.update()
    
    # CONSTRAINT: do not exceed program max recs
    for p in programs:
        model.addConstr(
            gp.quicksum(x[s, p] for s in nudged_students_dict[p]) <= max_num_nudges[max_num_nudges['code'] == p]['max_num_nudges'].iloc[0],
            name=f'program_{p}'
        )
    
    model.update()
    
    v = model.addVars(students_with_inventory, vtype=GRB.INTEGER, name='v', lb=0)
    sqrt_v = model.addVars(students_with_inventory, vtype=GRB.CONTINUOUS, name='sqrt_v')
    
    for s in students_with_inventory:
        
        # total matches for student s 
        model.addConstr(v[s] == gp.quicksum(x[s,p] for p in inventory_dict[s]), name=f'count_{s}')
    
        # sqrt matches for student s
        model.addGenConstrPow(v[s], sqrt_v[s], 0.5, name=f'sqrt_constr{s}')
        
    if 'sqrt' in objective_fxn:
        model.setObjective(gp.quicksum(sqrt_v[s] for s in students_with_inventory), GRB.MAXIMIZE) # only sum for students who have at least one program in inventory
    elif 'linear' in objective_fxn:
        model.setObjective(gp.quicksum(v[s] for s in students_with_inventory), GRB.MAXIMIZE) # only sum for students who have at least one program in inventory
    
    if run_silently:
        model.Params.OutputFlag = 0
        model.setParam('LogToConsole', 0)

    model.setParam("Presolve", 2)
    model.setParam('NonConvex', 2)
    model.setParam('MIPGap', mip_gap)
    model.optimize()

    recommendations = {
        s: [p for p in inventory_dict[s] if x[s, p].X > 0.5]
        for s in students
    }

    return pd.Series(recommendations).apply(lambda x: random.sample(x, len(x)))

def generate_recs(student_df_path,
                  seatgroup_path,
                  allocation_method, 
                  max_nudge_dist, 
                  acceptance_min,
                  acceptance_max,
                  assumed_adopt_rate,
                  nudge_caps_output_dir,
                  recs_output_dir,
                  trial,
                  treat_all=True,
                  num_treatment_intensity_groups=3):
    
### Load data ###
    student_df = pd.read_csv(student_df_path)
    seatgroup_df = pd.read_csv(seatgroup_path)
    seatgroup_df = seatgroup_df[seatgroup_df['grade_level'] == 9]
    seatgroup_df = seatgroup_df.sort_values(['program_code', 'seat_group'])
    
### Create new dataframe for storing recommendation data ###
    recommendation_data = pd.DataFrame({'student_id_scram': student_df['student_id_scram'],
                                        'currentschooldbn': student_df['currentschooldbn'],
                                        'ell': student_df['ell'].apply(lambda x: 1 if x=='Y' else 0),
                                        'edoptcategory': student_df['edoptcategory'],
                                        'homezipcode': student_df['zip'].apply(lambda x: str(int(x)) if (isinstance(x, (int, float)) and not pd.isna(x)) else None),
                                        'ethnicity': student_df['ethnicity'],
                                        'frl_match': student_df['frl_match'],
                                        'matched_program': student_df['matched_program'],
                                        'curr_profile': student_df['curr_profile'].apply(safe_eval).tolist(),
                                        't1_inventory': student_df['t1_inventory'].apply(safe_eval).tolist(),
                                        f't1_inventory_within_{max_nudge_dist}': student_df[f't1_inventory_within_{max_nudge_dist}'].apply(safe_eval).tolist()})
    
    recommendation_data.set_index('student_id_scram', inplace=True)

### Sample students into treatment and control based on school treatment intensities ###
    recommendation_data['sampled_t1_inventory'] = [[] for _ in range(len(recommendation_data))]
    recommendation_data['counterfactual_sampled_t1_inventory'] = [[] for _ in range(len(recommendation_data))]
    eligible_students_df = recommendation_data[recommendation_data[f't1_inventory_within_{max_nudge_dist}'].apply(lambda x: len(x) > 0)]

    if treat_all:
        recommendation_data.loc[eligible_students_df.index, 'treatment_intensity'] = 1
        recommendation_data.loc[eligible_students_df.index, 'treatment'] = 1
        recommendation_data.loc[eligible_students_df.index, 'pure_control'] = 0
        recommendation_data.loc[eligible_students_df.index, 'in_treatment_school'] = 1
        recommendation_data.loc[eligible_students_df.index, 'untreated_in_treatment_school'] = 0
    else:
        target_ms_groups = [[] for _ in range(num_treatment_intensity_groups)]
        treatment_intensity_scale = int(100 / (num_treatment_intensity_groups - 1))

        for i in range(num_treatment_intensity_groups):
            with open(f'inputs/ms_{str(i*treatment_intensity_scale)}_treatment.txt', 'r') as f:
                target_ms_groups[i] = [line.strip() for line in f]

        for i in range(num_treatment_intensity_groups): print(len(target_ms_groups[i]))

        for i in range(num_treatment_intensity_groups):
            students_at_schools = recommendation_data[recommendation_data['currentschooldbn'].isin(target_ms_groups[i])]
            eligible_students_at_schools = eligible_students_df[eligible_students_df['currentschooldbn'].isin(target_ms_groups[i])]
            recommendation_data.loc[students_at_schools.index, 'treatment_intensity'] = i * treatment_intensity_scale / 100
            recommendation_data.loc[eligible_students_at_schools.index, 'treatment'] = 0
            
            if i == 0:
                recommendation_data.loc[eligible_students_at_schools.index, 'pure_control'] = 1
                recommendation_data.loc[students_at_schools.index, 'in_treatment_school'] = 0
                recommendation_data.loc[eligible_students_at_schools.index, 'untreated_in_treatment_school'] = 0
            else:
                recommendation_data.loc[eligible_students_at_schools.index, 'pure_control'] = 0
                recommendation_data.loc[students_at_schools.index, 'in_treatment_school'] = 1
                recommendation_data.loc[eligible_students_at_schools.index, 'untreated_in_treatment_school'] = 1
            
            treatment_students = eligible_students_at_schools.groupby('currentschooldbn', group_keys=False).apply(lambda x: x.sample(frac=i*treatment_intensity_scale / 100))
            recommendation_data.loc[treatment_students.index, 'treatment'] = 1
            recommendation_data.loc[treatment_students.index, 'untreated_in_treatment_school'] = 0
    
    treatment_idx_sample = recommendation_data[recommendation_data['treatment'] == 1].index
    control_idx_sample = recommendation_data[recommendation_data['treatment'] == 0].index
    recommendation_data.loc[treatment_idx_sample, 'sampled_t1_inventory'] = recommendation_data.loc[treatment_idx_sample, f't1_inventory_within_{max_nudge_dist}']
    recommendation_data.loc[control_idx_sample, 'counterfactual_sampled_t1_inventory'] = recommendation_data.loc[control_idx_sample, f't1_inventory_within_{max_nudge_dist}']
    
### Get nudge_capacities ###
    max_num_nudges = pd.read_csv(f'{nudge_caps_output_dir}/nudge_capacities_{int(acceptance_min*100)}_{int(acceptance_max*100)}_{int(assumed_adopt_rate*100)}.csv', index_col=0).iloc[:, -1].rename('max_num_nudges').rename_axis('code').reset_index()
    
### Make recommendations ###
    if 'optimize' in allocation_method:
        recommendation_data['recommendations'] = optimize_for_recs(recommendation_data, allocation_method, max_num_nudges)
        recommendation_data['counterfactual_recommendations'] = optimize_for_recs(recommendation_data, allocation_method, max_num_nudges, counterfactual=True)
    elif allocation_method == 'all_eligible':
        recommendation_data['recommendations'] = [[] for _ in range(len(recommendation_data))]
        recommendation_data['counterfactual_recommendations'] = [[] for _ in range(len(recommendation_data))]
        
        recommendation_data.loc[treatment_idx_sample, 'recommendations'] = recommendation_data.loc[treatment_idx_sample, f't1_inventory_within_{max_nudge_dist}']
        recommendation_data.loc[control_idx_sample, 'counterfactual_recommendations'] = recommendation_data.loc[control_idx_sample, f't1_inventory_within_{max_nudge_dist}']
    elif allocation_method == 'random_x_per_student':
        recommendation_data['recommendations'] = recommendation_data.apply(lambda row: 
                                                                          random.sample(row[f't1_inventory_within_{max_nudge_dist}'], min(3, len(row[f't1_inventory_within_{max_nudge_dist}']))) if row.name in treatment_idx_sample else [], axis=1)
        recommendation_data['counterfactual_recommendations'] = recommendation_data.apply(lambda row: 
                                                                          random.sample(row[f't1_inventory_within_{max_nudge_dist}'], min(3, len(row[f't1_inventory_within_{max_nudge_dist}']))) if row.name in control_idx_sample else [], axis=1)

    recommendation_data.to_csv(f'{recs_output_dir}/recommendation_data_{int(acceptance_min*100)}_{int(acceptance_max*100)}_{int(assumed_adopt_rate*100)}_{allocation_method}_{trial}.csv')

    return recommendation_data
