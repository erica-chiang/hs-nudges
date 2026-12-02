import random
import numpy as np


def add_to_top_independently(recs, curr_profile, p):
    mask = np.random.rand(len(recs)) < p
    return [prog for prog, add_to_list in zip(recs, mask) if add_to_list] + curr_profile


def model_student_adoption(recommendation_data, recommendation_col_name, student_adoption_pattern, adopt_rate_50, adopt_rate_100, output_suffix=''):

    has_recs_mask = recommendation_data[recommendation_col_name].apply(lambda recommendations: len(recommendations) > 0)
    eligible_idx = recommendation_data[has_recs_mask].index
    recommendation_data.loc[eligible_idx, 'true_adopt_rate'] = recommendation_data.loc[eligible_idx, 'treatment_intensity'].apply(lambda intensity: (adopt_rate_50 if intensity == 0.5 else adopt_rate_100))

    output_col = f'post_nudge_profile{output_suffix}'

    if student_adoption_pattern == 'original':
        recommendation_data[output_col] = recommendation_data['curr_profile'].apply(list)

    elif student_adoption_pattern == 'add_to_top':
        recommendation_data[output_col] = recommendation_data['curr_profile'].apply(lambda x: x)
        recommendation_data.loc[eligible_idx, output_col] = recommendation_data.loc[eligible_idx].apply(lambda row: random.sample(row[recommendation_col_name], len(row[recommendation_col_name])) + row['curr_profile'] if (np.random.rand() < row['true_adopt_rate']) else row['curr_profile'], axis=1)
    

    elif student_adoption_pattern == 'add_to_top_independently':
        recommendation_data[output_col] = recommendation_data.apply(lambda row: add_to_top_independently(row[recommendation_col_name], row['curr_profile'], row['true_adopt_rate']), axis=1)

    elif student_adoption_pattern == 'add_one_to_top':
        recommendation_data[output_col] = recommendation_data['curr_profile'].apply(lambda x: x)
        recommendation_data.loc[eligible_idx, output_col] = recommendation_data.loc[eligible_idx].apply(lambda row: random.sample(row[recommendation_col_name], 1) + row['curr_profile'] if (np.random.rand() < row['true_adopt_rate']) else row['curr_profile'], axis=1)
        
    else:
        raise ValueError(f'Unknown student_adoption_pattern: {student_adoption_pattern}')

    return recommendation_data