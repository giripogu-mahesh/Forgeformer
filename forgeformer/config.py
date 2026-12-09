"""Central configuration for the manually wired ForgeFormer model."""

MIN_OPERAND = 10
MAX_OPERAND = 99

SEQ_LEN = 7
CONTENT_DIM = 21
POSITION_DIM = SEQ_LEN
D_MODEL = CONTENT_DIM + POSITION_DIM

POS_A_TENS = 0
POS_A_UNITS = 1
POS_PLUS = 2
POS_B_TENS = 3
POS_B_UNITS = 4
POS_UNITS_SLOT = 5
POS_TENS_SLOT = 6

# Content feature layout:
# [0:10] first digit / first operand field
# [10:20] second digit / second operand field
# [20] operator or carry channel
DIGIT_FEATURES = 10
FIRST_DIGIT = slice(0, 10)
SECOND_DIGIT = slice(10, 20)
AUX_FEATURE = 20
POSITION_FEATURE_START = CONTENT_DIM

