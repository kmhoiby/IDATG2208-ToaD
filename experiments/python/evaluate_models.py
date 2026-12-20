import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors
import re
import argparse
import lightgbm as lgb
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, r2_score
from sklearn.datasets import load_svmlight_file

# AI assistance:
# ChatGPT was used to assist with implementation, debugging,
# and documentation of the model evaluation and memory
# estimation procedures. See the report appendix for details.

def GetValueFromOut(filename, key):
    input = open(filename, "r")
    ret = 0.0
    for line in input.readlines():
        if key + ' :' in line:
            ret = float(line.split(key+' :')[-1])
    return ret

def GetValueFromOutBits(filename):
    """Estimate compact ToaD model storage in bits from the training log.

    The estimate combines the reported storage components and does not
    represent measured runtime memory consumption.
    """
    key1_pattern = r'Bits Bool Thresholds:\s*(\d+)'
    key2_pattern = r'Bits float thresholds:\s*(\d+)'
    key3_pattern = r'Bits References inside Trees:\s*(\d+)'
    key4_pattern = r'Bits Feature Threshold mapping:\s*(\d+)'
    key5_pattern = r'Bits Feature float leaves:\s*(\d+)'

    with open(filename, "r") as input:
        ret1 = None
        ret2 = None
        ret3 = None
        ret4 = None
        ret5 = None

        for line in input:
            match1 = re.search(key1_pattern, line)
            match2 = re.search(key2_pattern, line)
            match3 = re.search(key3_pattern, line)
            match4 = re.search(key4_pattern, line)
            match5 = re.search(key5_pattern, line)

            if match1:
                ret1 = float(match1.group(1))
            if match2:
                ret2 = float(match2.group(1))
            if match3:
                ret3 = float(match3.group(1))
            if match4:
                ret4 = float(match4.group(1))
            if match5:
                ret5 = float(match5.group(1))
    values = [ret1, ret2, ret3, ret4, ret5]

    if any(value is None for value in values):
        raise ValueError(
            f"Missing memory measurements in {filename}"
        )
    return sum(values)

def GetValueFromTXT(filename, key, sum_up=False):
    """Extract a stored parameter or statistic from a LightGBM model file.

    When sum_up is enabled, aggregate matching values across the model file.
    """
    input = open(filename, "r")
    ret = 0.0
    for line in input.readlines():
        if line.startswith(key + '='):
            if key == 'objective':
                ret = line.split(key+'=')[-1]
            elif sum_up:
                ret += float(line.split(key+'=')[-1])
            else:
                ret = float(line.split(key+'=')[-1])
        elif line.startswith('[' + key + ': ') and key != 'num_leaves':
            try:
                ret = float(line.split(key+': ')[-1][:-2])
            except:
                ret = line.split(key+': ')[-1][:-2]
    return ret

def calcAccuracy(model_path, data_path, classes=1, label_column=None):
    """Evaluate a trained model using dataset-specific prediction metrics.

    Regression models are evaluated using RMSE and R², while binary
    classification models are evaluated using accuracy and ROC AUC.
    """
    # Fix the path automatically if it does not exist.
    if not os.path.exists(data_path):
        if os.path.exists(os.path.join('experiments', data_path)):
            data_path = os.path.join('experiments', data_path)
    model = lgb.Booster(model_file=model_path)

    # Preserve the one-based LIBSVM indices used during training.
    # The unused column at index zero must be retained for prediction.
    # Explicitly specify the model's feature count to preserve dimensions
    # even when the test data contains no entries for the final feature.
    if classes == 1 and not data_path.endswith('.csv'):
        X_test, y_true = load_svmlight_file(
            data_path,
            zero_based=True,
            n_features=model.num_feature(),
        )

        y_pred = model.predict(X_test)

        other = roc_auc_score(y_true, y_pred)
        accuracy = accuracy_score(
            y_true, (y_pred > 0.5).astype(int)
        )

        return accuracy, other

    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path, header=None)
        test_data = lgb.Dataset(df.iloc[:,:int(label_column)], label=df.iloc[:,int(label_column)], free_raw_data=False)
    else:
        test_data = lgb.Dataset(data_path, free_raw_data=False)
    test_data.construct()

    y_pred = model.predict(test_data.get_data())


    if classes == 0: # regression
        other = r2_score(test_data.get_label(), y_pred)
        accuracy = np.sqrt(mean_squared_error(test_data.get_label(), y_pred))
    elif classes > 1:
        other = roc_auc_score(test_data.get_label(), y_pred, multi_class='ovo')
        accuracy = accuracy_score(test_data.get_label(), np.argmax(y_pred, axis=1))

    else:
        if data_path.endswith('.csv'):
            y_true = test_data.get_label()

        other = roc_auc_score(y_true, y_pred)
        accuracy = accuracy_score(
            y_true, (y_pred > 0.5).astype(int)
        )

    return accuracy, other
def extract_key(filename):
    # Use regular expressions to find the numbers after specific prefixes
    match_datams = re.search(r'datams-(\d+)', filename)
    match_fp = re.search(r'fp-([0-9.]+)', filename)
    match_tp = re.search(r'tp-([0-9.]+)', filename)
    match_tree = re.search(r'tree-(\d+)', filename)
    match_depth = re.search(r'depth-(\d+)', filename)

    # Extract the numbers, using 0 if the pattern isn't found
    datams = int(match_datams.group(1)) if match_datams else 0
    fp = float(match_fp.group(1)) if match_fp else 0.0
    tp = float(match_tp.group(1)) if match_tp else 0.0
    tree = int(match_tree.group(1)) if match_tree else 0
    depth = int(match_depth.group(1)) if match_depth else 0

    # Create a tuple for sorting
    return (datams, fp, tp, tree, depth)

# keyword is the substring of the filename to search for in model.txt and .out files
def plotMetrics(keyword, df_key='', log_scale=False, dataset=None, dont_plot=True, get_baseline=True, directory='', model_dir='models', result_dir='results', project_dir='.'):
    """Evaluates the model files that end with the specified keyword in the filename and plots various metrics.
    keyword : str
        The keyword to identify the model files.
    df_key : str, optional
        The key to plot on the x-axis; mostly either 'tinygbdt_penalty_split' or 'tinygbdt_penalty_feature'.
    log_scale : bool, optional
        Whether to use a logarithmic scale for the plots (default is False).
    dataset : str, optional
        The dataset to use (default is None).
        Currently not in use. Test dataset is received from the model file.
    dont_plot : bool, optional
        If True, the function will not generate plots (default is False).
    get_baseline : bool, optional
        If True, baseline models will also be evaluated (default is True).
    Returns
    -------
    str
        The filename of the saved DataFrame in CSV format.
    """
    model_path = os.path.join(project_dir, model_dir, directory)

    sorted_dir = sorted(
        os.listdir(model_path),
        key=extract_key
    )

    # Include baseline models from their separate directory
    if get_baseline:
        baseline_path = os.path.join(
            project_dir, model_dir, directory + '-baseline'
        )

        sorted_dir += [
            os.path.join(baseline_path, fn)
            for fn in sorted(
                os.listdir(baseline_path),
                key=extract_key
            )
            if fn.endswith('.txt')
        ]
    setting_value = []
    accuracies = []
    logloss = []
    rmse = []
    no_features = []
    no_thresholds = []
    no_leaves = []
    no_trees = []
    our_bits = []
    lgb_bits = []
    tinygbdt_penalty_feature = []
    tinygbdt_penalty_split = []
    num_iterations = []
    max_depth = []
    tinygbdt_forestsize = []
    model_types = []
    rmse_values = []
    mse_values = []
    r2_values = []
    roc_values = []
    memory_bits = []
    seed_values = []
    num_classes = 0
    objective = ""
    data = ""

    if df_key=='':
        df_key = ''

    for fn in sorted_dir:

        # Only evaluate model files
        if not fn.endswith(".txt"):
            continue

        is_baseline = os.path.dirname(fn) != ''

        if is_baseline:
            filepath = fn
            model_types.append('LightGBM')
        else:
            filepath = os.path.join(
                project_dir, model_dir, directory, fn
            )
            model_types.append('ToaD')

        # Find the corresponding log file
        out_filepath = os.path.splitext(filepath)[0] + '.out'

        if not os.path.exists(out_filepath) and not is_baseline:
            out_filepath = out_filepath.replace(
                directory + 'ms-',
                directory + '-ms-'
            )

        if not os.path.exists(out_filepath):
            raise FileNotFoundError(out_filepath)

        # Verify that training completed successfully
        with open(out_filepath, "r") as log:
            if "Finished training" not in log.read():
                raise RuntimeError(
                    f"Incomplete training: {out_filepath}"
                )

        logloss.append(GetValueFromOut(out_filepath, 'logloss'))
        rmse.append(GetValueFromOut(out_filepath, 'rmse'))

        if is_baseline:
            no_features.append(np.nan)
            no_thresholds.append(np.nan)
            our_bits.append(np.nan)
        else:
            no_features.append(GetValueFromOut(out_filepath, '#features'))
            no_thresholds.append(GetValueFromOut(out_filepath, '#thresholds'))
            our_bits.append(GetValueFromOutBits(out_filepath))

        if fn.endswith(".txt"):
            no_trees.append(GetValueFromTXT(filepath, 'Tree')+1)
            setting_value.append(GetValueFromTXT(filepath, keyword))
            no_leaves.append(GetValueFromTXT(filepath, 'num_leaves', sum_up=True))
            lgb_bits.append(GetValueFromTXT(filepath, 'model_size', sum_up=True))
            num_iterations.append(GetValueFromTXT(filepath, 'num_iterations'))
            max_depth.append(GetValueFromTXT(filepath, 'max_depth'))
            tinygbdt_penalty_feature.append(GetValueFromTXT(filepath, 'tinygbdt_penalty_feature'))
            tinygbdt_penalty_split.append(GetValueFromTXT(filepath, 'tinygbdt_penalty_split'))
            tinygbdt_forestsize.append(GetValueFromTXT(filepath, 'tinygbdt_forestsize'))
            # Validate baseline configuration
            if is_baseline:
                if (
                    tinygbdt_forestsize[-1] != 0
                    or tinygbdt_penalty_feature[-1] != 0
                    or tinygbdt_penalty_split[-1] != 0
                ):
                    raise ValueError(
                        f"Invalid LightGBM baseline: {filepath}"
                    )

                memory_bits.append(lgb_bits[-1])
            else:
                memory_bits.append(our_bits[-1])

            if not np.isfinite(memory_bits[-1]) or memory_bits[-1] <= 0:
                raise ValueError(
                    f"Invalid memory measurement: {filepath}"
                )
            num_classes =  GetValueFromTXT(filepath, 'num_class')
            valid_data = GetValueFromTXT(filepath, 'valid')
            label_column = GetValueFromTXT(filepath, 'label_column')
            objective =  GetValueFromTXT(filepath, 'objective').strip()
            print(filepath)
            print(valid_data)
            accuracy = np.nan
            rmse_py = np.nan
            mse = np.nan
            r2 = np.nan
            roc = np.nan

            if objective == 'multiclass':
                accuracy, roc = calcAccuracy(
                    filepath, valid_data, classes=int(num_classes)
                )

            elif objective == 'binary':
                accuracy, roc = calcAccuracy(
                    filepath, valid_data, classes=int(num_classes)
                )

            elif objective == 'regression':
                rmse_py, r2 = calcAccuracy(
                    filepath, valid_data,
                    classes=0,
                    label_column=label_column
                )
                mse = rmse_py ** 2

            else:
                raise ValueError(f"Unknown objective: {objective}")

            accuracies.append(accuracy)
            rmse_values.append(rmse_py)
            mse_values.append(mse)
            r2_values.append(r2)
            roc_values.append(roc)
            seed_values.append(
                int(GetValueFromTXT(filepath, 'seed'))
            )
            data = GetValueFromTXT(filepath, 'data')
        else:
            continue

    for name, arr in {
        "no_trees": no_trees,
        "max_trees": num_iterations,
        "max_depth": max_depth,
        "no_features": no_features,
        "no_thresholds": no_thresholds,
        "no_leaves": no_leaves,
        "our_bits": our_bits,
        "lgb_bits": lgb_bits,
        "accuracy": accuracies,
        "pen_feature": tinygbdt_penalty_feature,
        "pen_split": tinygbdt_penalty_split,
        "forestsize": tinygbdt_forestsize,
        "model": model_types,
        "rmse": rmse_values,
        "mse": mse_values,
        "r2": r2_values,
        "roc_auc": roc_values,
        "memory_bits": memory_bits,
        "seed": seed_values,
    }.items():
        print(name, len(arr))



    df = pd.DataFrame({
        'no_trees': no_trees,
        'max_trees': num_iterations,
        'max_depth': max_depth,
        'no_features': no_features,
        'no_thresholds': no_thresholds,
        'no_leaves': no_leaves,
        'our_bits': our_bits,
        'lgb_bits': lgb_bits,
        'accuracy': accuracies,
        'tinygbdt_penalty_feature': tinygbdt_penalty_feature,
        'tinygbdt_penalty_split': tinygbdt_penalty_split,
        'tinygbdt_forestsize': tinygbdt_forestsize,

        # Additional columns for the portfolio project
        'model': model_types,
        'rmse': rmse_values,
        'mse': mse_values,
        'r2': r2_values,
        'roc_auc': roc_values,
        'memory_bits': memory_bits,
        'seed': seed_values
    })

    # Verify that each model configuration is unique
    configuration_columns = [
        'seed',
        'model',
        'max_trees',
        'max_depth',
        'tinygbdt_penalty_feature',
        'tinygbdt_penalty_split',
        'tinygbdt_forestsize'
    ]

    duplicates = df.duplicated(
        subset=configuration_columns,
        keep=False
    )

    if duplicates.any():
        raise ValueError(
            "Duplicate model configurations found:\n"
            + df.loc[duplicates, configuration_columns]
            .to_string(index=False)
        )

    df_filename = (keyword
                   +'_'+str(objective)
                   +'_'+str(data[5:])
                    +'_penF'+str(tinygbdt_penalty_feature[-1])
                    +'_penT'+str(tinygbdt_penalty_split[-1])
                   +'_maxtrees'+str(num_iterations[-1])
                   +'_maxdepth'+str(max_depth[-1])
                   + '_maxsize'+str(tinygbdt_forestsize)
                   +'_logscale'+str(log_scale)
                   +'.csv')

    res_dir = os.path.join(project_dir, result_dir, directory)
    os.makedirs(res_dir, exist_ok=True)

    output_file = os.path.join(res_dir, 'results.csv')

    # Write to a temporary file before replacing the final CSV
    with tempfile.NamedTemporaryFile(
        mode='w',
        suffix='.csv',
        dir=res_dir,
        delete=False
    ) as tmp:
        temp_file = tmp.name

    try:
        df.to_csv(temp_file, index=False)
        os.replace(temp_file, output_file)
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    return output_file


parser = argparse.ArgumentParser(description="Name of the dataset")
parser.add_argument('dataset', type=str, help='the datasetname', )
parser.add_argument('--model_dir', type=str, default='models', help='model folder name')
parser.add_argument('--result_dir', type=str, default='results', help='result folder name')
parser.add_argument('--project_dir', type=str, default='experiments', help='top level folder to save project results')
args = parser.parse_args()

# You can access the arguments using args.string_arg and args.directory
# print(f"String argument: {args}")

df_path = plotMetrics('grid', df_key='tinygbdt_penalty_split', log_scale = True, directory=args.dataset, model_dir=args.model_dir, result_dir=args.result_dir, project_dir=args.project_dir)
