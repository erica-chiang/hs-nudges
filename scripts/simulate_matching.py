import pandas as pd
import pickle
import numpy as np
import copy

def prefs_from_values(values):
    return np.argsort(-np.array(values)).tolist()

def student_rank_of_match(student_prefs, student_matches, unmatched_value=0):
    ranks = [unmatched_value for _ in range(len(student_prefs))]
    for student in range(len(student_prefs)):
        if student_matches[student] != -1:
            ranks[student] = (
                student_prefs[student].index(student_matches[student]) + 1
            )
    return ranks

# Student-proposing deferred acceptance.
# Students and colleges are represented by zero-based integer indices.
# Preference lists are ordered from most to least preferred.
def run_DA(student_prefs, college_prefs, college_caps):
    # Assert that the number of colleges is consistent in college_prefs and college_caps
    assert len(college_prefs) == len(college_caps), 'college_prefs and college_caps must have the same length'
    
    num_students = len(student_prefs)
    num_colleges = len(college_prefs)     
    round = 0
    
    college_prefs_inv = [[0 for _ in range(num_students)] for _ in range(num_colleges)]
    for c in range(num_colleges):
        for rank, i in enumerate(college_prefs[c]):
            college_prefs_inv[c][i] = rank
            
    # all students are initially unmatched
    student_matches = [-1 for _ in range(num_students)]
    
    # all spots in a college are initially vacant
    college_matches = [[-1 for _ in range(college_caps[c])] for c in range(num_colleges)]
    
    # the list of students that are currently being considered by a college
    college_applicants = [[] for _ in range(num_colleges)]
    
    # the list of student_preference lists containing only colleges the student has yet to apply to
    student_remaining_prefs = copy.deepcopy(student_prefs)
    
    # continue the matching process while some students remain unmatched and have colleges they have yet to apply to
    while any(student_matches[i] == -1 and len(student_remaining_prefs[i]) > 0 for i in range(num_students)):
        round += 1
        
        # each unmatched student applies to their top remaining college (unless they have applied to all colleges on their list already)
        for i in range(num_students):
            if student_matches[i] == -1 and len(student_remaining_prefs[i]) > 0:
                # the student applies to their most preferred college left on their list
                college_applicants[student_remaining_prefs[i].pop(0)].append(i)
                
        # each college considers students who applied to it in the current round and updates its tentative matches
        for c in range(num_colleges):
            
            # consider each applicant to the college
            while(len(college_applicants[c])) > 0:
                  i = college_applicants[c].pop(0)
                  if i in college_prefs[c]:

                      # update id to represent the index such that college c prefers student i to all students at or below that index
                      id = -1
                      while id < college_caps[c] - 1 and (college_matches[c][id+1] == -1 or college_prefs_inv[c][i] < college_prefs_inv[c][college_matches[c][id+1]]):
                          id += 1

                      # if student i is better than some of the currently matched students, update the matched students to remain in sorted order
                      if id >= 0:
                          # if bottom spot at the college is occupied, the student occupying that spot is unmatched
                          if college_matches[c][0] != -1:
                              student_matches[college_matches[c][0]] = -1

                          # insert student i into the correct sorted position and shift students down accordingly
                          for j in range(id):
                              college_matches[c][j] = college_matches[c][j+1]
                          college_matches[c][id] = i

                          # update the match for student i
                          student_matches[i] = c

    return student_matches, college_matches

def programs_to_seatgroup_args(num_seat_groups_dict, seatgroup_arg_dict, programs):
    seatgroups = []
    for programcode in programs:
        if pd.notnull(programcode) and (programcode in num_seat_groups_dict):
            for seat_group_index in range(num_seat_groups_dict[programcode]):
                seatgroups.append(f'{programcode}-{seat_group_index + 1}')
                
    return [seatgroup_arg_dict[seatgroup] for seatgroup in seatgroups]

def simulate_program_matches(
    student_df,
    seatgroup_df,
    student_applications,
    rankings_path='inputs/synthetic_seatgroup_rankings.pkl',
):
    assert(student_df.shape[0] == len(student_applications))
    true_matches_to_programs = student_df['matched_program'].value_counts().reset_index()
    
    seatgroup_df['seatgroup_code'] = seatgroup_df['program_code'] + '-' + seatgroup_df['seat_group'].astype(str)
    seatgroup_df['seatgroup_fraction'] = seatgroup_df['seat_group_target'] / seatgroup_df.groupby('program_code')['seat_group_target'].transform('sum')

    estimates = true_matches_to_programs.merge(seatgroup_df[['program_code', 'seat_group_target', 'seatgroup_code', 'seatgroup_fraction']], left_on='matched_program', right_on='program_code')
    estimates['seatgroup_true_matches'] = (estimates['count'] * estimates['seatgroup_fraction']).apply(np.ceil).astype(int)
    estimates['capacity_for_simulation'] = estimates[['seatgroup_true_matches', 'seat_group_target']].max(axis=1)
    estimates = estimates.sort_values(['seatgroup_code'])

    ### CAPACITIES USING HISTORICAL MATCH NUMBERS ###
    # seatgroups = estimates['seatgroup_code'].tolist()
    # seatgroup_caps = estimates['capacity_for_simulation'].tolist()

    ### CAPACITIES BASED ON SEAT GROUP TARGETS IN DATA ###
    seatgroups = seatgroup_df['seatgroup_code'].tolist()
    seatgroup_caps = seatgroup_df['seat_group_target'].tolist()

    seatgroup_to_program_dict = {}
    for seatgroup in seatgroups:
        seatgroup_to_program_dict[seatgroup] = seatgroup[:4]
    
    num_seat_groups_dict = estimates.groupby('program_code')['seatgroup_code'].count().to_dict()
    seatgroup_arg_dict = {}
    for i, seatgroup in enumerate(seatgroups):
        seatgroup_arg_dict[seatgroup] = i
    
    students = student_df['student_id_scram'].tolist()
    student_id_to_index = {v: i for i, v in enumerate(students)}
    student_prefs = [programs_to_seatgroup_args(num_seat_groups_dict, seatgroup_arg_dict, student_app) for student_app in student_applications]

    with open(rankings_path, 'rb') as f:
        seatgroup_to_ranking_dict = pickle.load(f)
    seatgroup_prefs_student_id = [seatgroup_to_ranking_dict[seatgroup] for seatgroup in seatgroups]
    seatgroup_prefs = [[student_id_to_index[student_id] for student_id in inner if student_id in student_id_to_index] for inner in seatgroup_prefs_student_id] # MODIFIED

    student_matches, seatgroup_matches = run_DA(student_prefs, seatgroup_prefs, seatgroup_caps)
    return [seatgroup_to_program_dict[seatgroups[i]] if i>=0 else None for i in student_matches]
