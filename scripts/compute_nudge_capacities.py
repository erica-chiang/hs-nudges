import importlib
from . import generate_recs_lib
from . import simulate_matching
from . import model_student_adoption

importlib.reload(generate_recs_lib)
importlib.reload(simulate_matching)
importlib.reload(model_student_adoption)

import ast
import numpy as np
import pandas as pd
import os


def safe_eval(x):
    try:
        return ast.literal_eval(x)
    except:
        return x

def test_nudge_caps(recommendation_data, nudge_caps, iteration, offer_likelihood_df, seatgroup_df, program_codes, student_adoption_pattern, adoption_rate):
    curr_highprob_acceptance_rates = pd.Series(index=program_codes)

    max_nudges = pd.DataFrame({'code':nudge_caps.index, 'max_num_nudges':nudge_caps.values})
    recommendation_data[f'recommendations_iteration{iteration}'] = generate_recs_lib.optimize_for_recs(recommendation_data, 'optimize_sqrt', max_nudges, run_silently=True)
    recommendation_data = model_student_adoption.model_student_adoption(recommendation_data, f'recommendations_iteration{iteration}', student_adoption_pattern, adoption_rate, adoption_rate, f'_{iteration}')
    
    matches = simulate_matching.simulate_program_matches(recommendation_data, seatgroup_df, recommendation_data[f'post_nudge_profile_{iteration}'])
    recommendation_data[f'matches_iteration{iteration}'] = matches

    recommendation_data = recommendation_data.reset_index()

    max_profile_len = recommendation_data[f'post_nudge_profile_{iteration}'].apply(len).max()
    portfolios = np.stack(
        recommendation_data[f'post_nudge_profile_{iteration}'].apply(
            lambda profile: profile[:max_profile_len] + [None] * max(0, max_profile_len - len(profile))
        ).to_numpy()
    )
    matches = recommendation_data[f'matches_iteration{iteration}'].to_numpy().reshape(-1,1)

    profile_lengths = recommendation_data[f'post_nudge_profile_{iteration}'].apply(len).to_numpy()

    match_positions = profile_lengths.copy()
    has_match = recommendation_data[recommendation_data[f'matches_iteration{iteration}'].notna()].index

    match_positions[has_match] = np.argmax((portfolios == matches)[has_match], axis=1)

    row_indices = np.arange(portfolios.shape[1])

    pre_match_mask = row_indices < match_positions[:, None]
    true_applications_rejected = np.where(pre_match_mask, portfolios, None)

    match_mask = row_indices == match_positions[:, None]
    true_applications_accepted = np.where(match_mask, portfolios, None)

    recommendation_data[f'rejected_iteration{iteration}'] = list(true_applications_rejected)
    recommendation_data[f'accepted_iteration{iteration}'] = list(true_applications_accepted)

    for curr_progcode in program_codes: 
        students_rejected = recommendation_data[recommendation_data[f'rejected_iteration{iteration}'].apply(lambda x: curr_progcode in x)]
        students_accepted = recommendation_data[recommendation_data[f'accepted_iteration{iteration}'].apply(lambda x: curr_progcode in x)]

        rejected_student_offer_likelihoods = offer_likelihood_df.loc[offer_likelihood_df.index.intersection(students_rejected['student_id_scram']), curr_progcode]
        accepted_student_offer_likelihoods = offer_likelihood_df.loc[offer_likelihood_df.index.intersection(students_accepted['student_id_scram']), curr_progcode]

        num_highprob_rejected = (rejected_student_offer_likelihoods == 'HIGH_PROB').sum()
        num_highprob_accepted = (accepted_student_offer_likelihoods == 'HIGH_PROB').sum()

        try:
            highprob_acceptance_rate = num_highprob_accepted / (num_highprob_accepted + num_highprob_rejected)
            curr_highprob_acceptance_rates.loc[curr_progcode] = highprob_acceptance_rate
        except:
            curr_highprob_acceptance_rates.loc[curr_progcode] = np.nan

    return curr_highprob_acceptance_rates


def compute_nudge_capacities(seatgroup_path, offer_likelihood_path, student_df_path, seed_nudge_caps_path, nudge_caps_output_dir, student_adoption_pattern, adoption_rate, acceptance_min, acceptance_max, max_iterations=20):
    # Prep program data
    seatgroup_df = pd.read_csv(seatgroup_path)
    seatgroup_df = seatgroup_df[seatgroup_df['grade_level'] == 9]
    offer_likelihood_df = pd.read_csv(offer_likelihood_path, index_col=0)

    # Prep student data
    student_df = pd.read_csv(student_df_path)
    student_df['curr_profile'] = student_df['curr_profile'].apply(safe_eval)
    student_df['t1_inventory'] = student_df['t1_inventory'].apply(safe_eval)
    student_df['t1_inventory_within_45'] = student_df['t1_inventory_within_45'].apply(safe_eval)

    student_df['sampled_t1_inventory'] = student_df['t1_inventory_within_45'].apply(list)
    eligible_students = student_df['sampled_t1_inventory'].apply(len) > 0
    student_df.loc[eligible_students, 'treatment_intensity'] = 1.0

    # Iterate
    seed_nudge_caps = pd.read_csv(seed_nudge_caps_path, index_col=0)[str(adoption_rate)]
    prev_iter_nudge_caps = seed_nudge_caps.copy(deep=True)
    curr_iter_nudge_caps = seed_nudge_caps.copy(deep=True)
    all_iter_nudge_caps = pd.DataFrame({'0': seed_nudge_caps})
    iteration = 1
    os.makedirs(nudge_caps_output_dir, exist_ok=True)

    program_codes = seed_nudge_caps.index.tolist()

    while (not (prev_iter_nudge_caps == curr_iter_nudge_caps).all() or (iteration == 1)) and (iteration < max_iterations):

        prev_iter_nudge_caps = curr_iter_nudge_caps.copy(deep=True)
        curr_iter_highprob_acceptance_rates = test_nudge_caps(student_df, curr_iter_nudge_caps, iteration, offer_likelihood_df, seatgroup_df, program_codes, student_adoption_pattern, adoption_rate)

        for progcode in program_codes:
            progcode_nudge_cap = curr_iter_nudge_caps.loc[progcode]
            progcode_highprob_acceptance = curr_iter_highprob_acceptance_rates.loc[progcode]

            num_inventories_present = student_df[student_df['t1_inventory_within_45'].apply(lambda x: progcode in x)].shape[0]

            prev_iter = None # whether previous iteration increased or decreased nudge cap
            stop_next = False # to prevent infinite loop, force stop if nudge cap direction of change is reversed

            while (((progcode_highprob_acceptance < acceptance_min) or (progcode_highprob_acceptance > acceptance_max and progcode_nudge_cap < num_inventories_present))
                        and (progcode_nudge_cap >= 1)
                        and (not stop_next)):

                if progcode_highprob_acceptance > acceptance_max and progcode_nudge_cap < num_inventories_present:
                    if prev_iter == 'decrease': stop_next = True
                    prev_iter = 'increase'
                    progcode_nudge_cap += 1
                    curr_iter_nudge_caps.loc[progcode] = progcode_nudge_cap
                    curr_iter_highprob_acceptance_rates = test_nudge_caps(student_df, curr_iter_nudge_caps, iteration, offer_likelihood_df, seatgroup_df, program_codes, student_adoption_pattern, adoption_rate)
                    progcode_highprob_acceptance = curr_iter_highprob_acceptance_rates.loc[progcode]
                
                elif progcode_highprob_acceptance < acceptance_min:
                    if prev_iter == 'increase': stop_next = True
                    prev_iter = 'decrease'
                    progcode_nudge_cap -= 1
                    curr_iter_nudge_caps.loc[progcode] = progcode_nudge_cap
                    curr_iter_highprob_acceptance_rates = test_nudge_caps(student_df, curr_iter_nudge_caps, iteration, offer_likelihood_df, seatgroup_df, program_codes, student_adoption_pattern, adoption_rate)
                    progcode_highprob_acceptance = curr_iter_highprob_acceptance_rates.loc[progcode]

            all_iter_nudge_caps[str(iteration)] = curr_iter_nudge_caps
            all_iter_nudge_caps.to_csv(f'{nudge_caps_output_dir}/nudge_capacities_{int(acceptance_min*100)}_{int(acceptance_max*100)}_{int(adoption_rate*100)}_checkpoint.csv')
            print(progcode, progcode_nudge_cap, num_inventories_present)

        all_iter_nudge_caps.to_csv(f'{nudge_caps_output_dir}/nudge_capacities_{int(acceptance_min*100)}_{int(acceptance_max*100)}_{int(adoption_rate*100)}.csv')
        iteration += 1
