
from sklearn.model_selection import train_test_split
import sklearn.datasets as datasets
import numpy as np
import wget, bz2
import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context


def fetch_data(data, target, name, flatten=False, seed=42):
    # Create a separate directory for each seed
    output_dir = os.path.join(directory, f"seed_{seed}")
    os.makedirs(output_dir, exist_ok=True)

    # Split the dataset using the selected seed
    X_train, X_test, y_train, y_test = train_test_split(
        data, target, test_size=0.2, random_state=seed
    )

    # Flatten labels if necessary
    if flatten:
        y_train = y_train.flatten()
        y_test = y_test.flatten()

    # Save training and test data
    datasets.dump_svmlight_file(
        X_train, y_train,
        os.path.join(output_dir, name + ".train"),
        zero_based=False
    )

    datasets.dump_svmlight_file(
        X_test, y_test,
        os.path.join(output_dir, name + ".test"),
        zero_based=False
    )


# main function:
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Get datasets for experiments')
    parser.add_argument(
        '--directory',
        type=str,
        default=os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'data')
        ),
        help='Directory to save datasets'
    )
    parser.add_argument('--dataset', type=str, choices=['covtype', 'california_housing'], required=True, help='Dataset to prepare')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for dataset splitting')
    args = parser.parse_args()
    directory = args.directory

    if not os.path.exists(directory):
        os.makedirs(directory)

    ########################
    # Covtype dataset https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html
    if args.dataset == "covtype" and not all (os.path.exists(os.path.join(directory, f"seed_{args.seed}", filename)) for filename in ["convtype.train", "covtype.test"]):

        # Download the dataset only if it is not already available
        compressed_file = os.path.join(directory, "covtype.libsvm.binary.bz2")

        if not os.path.exists(compressed_file):
            wget.download(
                "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/covtype.libsvm.binary.bz2",
                compressed_file
            )

        with bz2.open(os.path.join(directory, 'covtype.libsvm.binary.bz2')) as f:
            # Decompress data from file
            content = f.read()
            # Write decompressed data to file
            with open(os.path.join(directory, 'covtype.libsvm.binary'), 'wb') as f:
                f.write(content)

        covtype_libsvm = datasets.load_svmlight_file(os.path.join(directory, 'covtype.libsvm.binary'))
        # convert target to [0,1] from [1,2]
        ids = np.where(covtype_libsvm[1] == 1)
        covtype_libsvm[1][ids]=0
        ids = np.where(covtype_libsvm[1] == 2)
        covtype_libsvm[1][ids]=1

        fetch_data(covtype_libsvm[0], covtype_libsvm[1], 'covtype', seed=args.seed)

    ########################
    # California housing dataset https://scikit-learn.org/dev/modules/generated/sklearn.datasets.fetch_california_housing.html
    if args.dataset == "california_housing" and not all(os.path.exists(os.path.join(directory, f"seed_{args.seed}", filename)) for filename in ["california_housing.train", "california_housing.test"]):
        housing = datasets.fetch_california_housing()
        fetch_data(housing.data, housing.target, 'california_housing', seed=args.seed)

    print(f"Dataset preparation completed: {args.dataset}, seed {args.seed}")
