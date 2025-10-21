set -x

#training
python examples/data_preprocess/lighteval_math.py
python examples/data_preprocess/gsm8k.py
python examples/data_preprocess/openr1_math_default.py

#testing
python examples/data_preprocess/test_gsm8k.py
python examples/data_preprocess/test_math500.py
python examples/data_preprocess/test_aime2024.py
python examples/data_preprocess/test_aime2025.py
python examples/data_preprocess/test_olympiad.py
