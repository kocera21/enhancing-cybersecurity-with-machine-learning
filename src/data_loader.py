"""
data_loader.py - NSL-KDD Dataset Loading & Preprocessing

This module handles loading the NSL-KDD dataset, assigning proper column names,
encoding categorical features, and separating data by attack type.

Reference: NSL-KDD dataset (improved version of KDD99)
    - R. Thomas and D. Pavithran, "A Survey of Intrusion Detection Models based
      on NSL-KDD Data Set," 2018.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# ──────────────────────────────────────────────────────────────────────
# NSL-KDD column definitions
# ──────────────────────────────────────────────────────────────────────
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level"
]

# ──────────────────────────────────────────────────────────────────────
# Attack-type mapping based on NSL-KDD documentation
# ──────────────────────────────────────────────────────────────────────
ATTACK_MAPPING = {
    # Normal
    "normal": "Normal",
    # DoS attacks
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    # Probe attacks
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe",
    "portsweep": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L attacks
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L",
    "phf": "R2L", "multihop": "R2L", "warezmaster": "R2L",
    "warezclient": "R2L", "spy": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    "worm": "R2L",
    # U2R attacks
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
    "httptunnel": "R2L",
}


def download_dataset(data_dir: str = "data") -> None:
    """
    Download the NSL-KDD dataset files if they are not already present.
    Files are fetched from the UNB (University of New Brunswick) mirror.
    """
    import urllib.request

    os.makedirs(data_dir, exist_ok=True)

    base_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
    files = {
        "KDDTrain+.txt": base_url + "KDDTrain%2B.txt",
        "KDDTest+.txt": base_url + "KDDTest%2B.txt",
    }

    for filename, url in files.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"[*] Downloading {filename} ...")
            urllib.request.urlretrieve(url, filepath)
            print(f"    -> Saved to {filepath}")
        else:
            print(f"[✓] {filename} already exists.")


def load_nsl_kdd(data_dir: str = "data"):
    """
    Load NSL-KDD train and test sets, returning DataFrames with proper
    column names and an added 'attack_type' column (DoS / Probe / R2L / U2R / Normal).

    Returns
    -------
    train_df : pd.DataFrame
    test_df  : pd.DataFrame
    """
    train_path = os.path.join(data_dir, "KDDTrain+.txt")
    test_path = os.path.join(data_dir, "KDDTest+.txt")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("[!] Dataset files not found. Attempting download ...")
        download_dataset(data_dir)

    train_df = pd.read_csv(train_path, header=None, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, header=None, names=COLUMN_NAMES)

    # Map specific attack labels -> general attack category
    train_df["attack_type"] = train_df["label"].map(ATTACK_MAPPING).fillna("Unknown")
    test_df["attack_type"] = test_df["label"].map(ATTACK_MAPPING).fillna("Unknown")

    # Drop the difficulty_level column (not needed for ML)
    train_df.drop("difficulty_level", axis=1, inplace=True)
    test_df.drop("difficulty_level", axis=1, inplace=True)

    return train_df, test_df


def encode_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Label-encode categorical columns (protocol_type, service, flag)
    so they can be used by scikit-learn algorithms.

    Returns
    -------
    train_df : pd.DataFrame  (encoded)
    test_df  : pd.DataFrame  (encoded)
    encoders : dict[str, LabelEncoder]
    """
    categorical_cols = ["protocol_type", "service", "flag"]
    encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        # Fit on the union of both sets to avoid unseen labels in test
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        le.fit(combined)
        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])
        encoders[col] = le

    return train_df, test_df, encoders


def prepare_binary_data(train_df: pd.DataFrame, test_df: pd.DataFrame,
                        attack_type: str):
    """
    Create binary classification data for one attack type vs. Normal.

    For the given attack_type (e.g. 'DoS'), labels become:
        1 = attack present
        0 = normal (no attack)

    Records of *other* attack types are excluded so the classifier
    focuses only on the target category.

    Parameters
    ----------
    train_df   : full training DataFrame (already encoded)
    test_df    : full testing DataFrame (already encoded)
    attack_type: one of 'DoS', 'Probe', 'R2L', 'U2R'

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    feature_cols = [c for c in train_df.columns if c not in ("label", "attack_type")]

    # Keep only Normal + target attack
    train_subset = train_df[train_df["attack_type"].isin([attack_type, "Normal"])].copy()
    test_subset = test_df[test_df["attack_type"].isin([attack_type, "Normal"])].copy()

    # Binary label: 1 = attack, 0 = normal
    train_subset["binary_label"] = (train_subset["attack_type"] == attack_type).astype(int)
    test_subset["binary_label"] = (test_subset["attack_type"] == attack_type).astype(int)

    X_train = train_subset[feature_cols].values
    y_train = train_subset["binary_label"].values
    X_test = test_subset[feature_cols].values
    y_test = test_subset["binary_label"].values

    return X_train, X_test, y_train, y_test


def get_attack_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a summary table with counts per attack type.
    Corresponds to Figure 13 in the report.
    """
    dist = df["attack_type"].value_counts().reset_index()
    dist.columns = ["Attack Type", "Count"]
    return dist


# ──────────────────────────────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train, test = load_nsl_kdd()
    print("\n=== Training Set Shape ===")
    print(train.shape)
    print("\n=== Test Set Shape ===")
    print(test.shape)
    print("\n=== Attack Distribution (Train) ===")
    print(get_attack_distribution(train).to_string(index=False))
    print("\n=== Attack Distribution (Test) ===")
    print(get_attack_distribution(test).to_string(index=False))
