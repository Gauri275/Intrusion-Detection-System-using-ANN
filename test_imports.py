print("Testing imports...")

try:
    import pandas
    print("✓ pandas OK")
except:
    print("✗ pandas FAILED")

try:
    import numpy
    print("✓ numpy OK")
except:
    print("✗ numpy FAILED")

try:
    import tensorflow
    print("✓ tensorflow OK")
except:
    print("✗ tensorflow FAILED")

try:
    from sklearn.preprocessing import StandardScaler
    print("✓ scikit-learn OK")
except:
    print("✗ scikit-learn FAILED")

print("\nAll imports tested!")
