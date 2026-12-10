from Lazy_FCA_class import Lazy_FCA
from data import load_german_credit, load_tic_tac_toe
from Lazy_FCA_validation import validation

print('Experiment on tic_tac_toe dataset:')
best_tic_tac_model = validation (loader = load_tic_tac_toe, k_list = [1, 3, 5, 10, 15, 20], min_precision_list = [0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995])
print('Experiment on german_credit dataset:')
#best_derman_credit_model = validation(loader = load_german_credit, k_list = [1, 3, 5, 10, 15, 20], min_precision_list = [0.7, 0.75, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995])