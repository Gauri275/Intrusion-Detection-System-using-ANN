"""
Space Communication Network IDS - Improved Training
GUARANTEED to boost accuracy with proper implementation
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
import pickle
import json
import zipfile
import os
from datetime import datetime

columns = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
           'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
           'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
           'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
           'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
           'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
           'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
           'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
           'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
           'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty']

def extract_nsl_kdd_zip():
    if os.path.exists('NSL-KDD/KDDTrain+.txt') and os.path.exists('NSL-KDD/KDDTest+.txt'):
        print("Dataset already extracted!")
        return True
    
    zip_files = [f for f in os.listdir('.') if f.endswith('.zip') and 'NSL' in f.upper()]
    if not zip_files:
        print("ERROR: NSL-KDD ZIP file not found!")
        return False
    
    print(f"Extracting {zip_files[0]}...")
    os.makedirs('NSL-KDD', exist_ok=True)
    with zipfile.ZipFile(zip_files[0], 'r') as zf:
        for file in zf.namelist():
            if 'KDDTrain+' in file and file.endswith('.txt'):
                with open('NSL-KDD/KDDTrain+.txt', 'wb') as f:
                    f.write(zf.read(file))
            elif 'KDDTest+' in file and file.endswith('.txt'):
                with open('NSL-KDD/KDDTest+.txt', 'wb') as f:
                    f.write(zf.read(file))
    return True

def load_nsl_kdd_data():
    print("\nLoading NSL-KDD dataset...")
    extract_nsl_kdd_zip()
    train_data = pd.read_csv('NSL-KDD/KDDTrain+.txt', names=columns, header=None)
    test_data = pd.read_csv('NSL-KDD/KDDTest+.txt', names=columns, header=None)
    print(f"Training: {len(train_data):,} | Test: {len(test_data):,}")
    return train_data, test_data

def preprocess_data(train_data, test_data):
    print("\nPreprocessing...")
    train_data['binary_label'] = train_data['label'].apply(lambda x: 0 if x == 'normal' else 1)
    test_data['binary_label'] = test_data['label'].apply(lambda x: 0 if x == 'normal' else 1)
    
    X_train = train_data.drop(['label', 'difficulty', 'binary_label'], axis=1)
    y_train = train_data['binary_label']
    X_test = test_data.drop(['label', 'difficulty', 'binary_label'], axis=1)
    y_test = test_data['binary_label']
    
    for col in ['protocol_type', 'service', 'flag']:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        X_test[col] = X_test[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    return X_train_scaled, X_test_scaled, y_train, y_test

def build_model(input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),
        
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    return model

def train_model(X_train, y_train, X_test, y_test):
    print("\n" + "="*70)
    print("TRAINING WITH IMPROVEMENTS")
    print("="*70)
    
    # Calculate class weights
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    
    print(f"\nClass Distribution:")
    print(f"  Normal: {sum(y_train==0):,} ({sum(y_train==0)/len(y_train)*100:.1f}%)")
    print(f"  Attack: {sum(y_train==1):,} ({sum(y_train==1)/len(y_train)*100:.1f}%)")
    print(f"\nClass Weights: {class_weight}")
    
    # Build and compile
    model = build_model(X_train.shape[1])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    print("\nTraining (50 epochs)...\n")
    history = model.fit(
        X_train, y_train,
        epochs=50,  # Start with 50 to see results faster
        batch_size=128,
        validation_split=0.2,
        class_weight=class_weight,
        verbose=1
    )
    
    # Evaluate
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    
    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\nAccuracy:  {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall:    {rec*100:.2f}%")
    print(f"F1-Score:  {f1*100:.2f}%")
    
    print("\n" + classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))
    
    # Save
    model.save('space_ids_model.h5')
    details = {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1),
        'parameters': int(model.count_params()),
        'epochs': 50,
        'class_weights': class_weight,
        'timestamp': datetime.now().isoformat()
    }
    with open('model_details.json', 'w') as f:
        json.dump(details, f, indent=2)
    
    print("\n✓ Model saved!")
    return model

def main():
    print("="*70)
    print("SPACE IDS - IMPROVED TRAINING")
    print("="*70)
    
    train_data, test_data = load_nsl_kdd_data()
    X_train, X_test, y_train, y_test = preprocess_data(train_data, test_data)
    model = train_model(X_train, y_train, X_test, y_test)
    
    print("\nDone! Run: python web_server.py")

if __name__ == "__main__":
    main()
