# -----------------------------
# Training Data
# -----------------------------
data = [
    ['Youth','High','No','Fair','No'],
    ['Youth','High','No','Excellent','No'],
    ['Middle','High','No','Fair','Yes'],
    ['Senior','Medium','No','Fair','Yes'],
    ['Senior','Low','Yes','Fair','Yes'],
    ['Senior','Low','Yes','Excellent','No'],
    ['Middle','Low','Yes','Excellent','Yes'],
    ['Youth','Medium','No','Fair','No'],
    ['Youth','Low','Yes','Fair','Yes'],
    ['Senior','Medium','Yes','Fair','Yes'],
    ['Youth','Medium','Yes','Excellent','Yes'],
    ['Middle','Medium','No','Excellent','Yes'],
    ['Middle','High','Yes','Fair','Yes'],
    ['Senior','Medium','No','Excellent','No']
]

# -----------------------------
# Test Sample
# -----------------------------
test_sample = ['Youth', 'Medium', 'Yes', 'Fair']

# -----------------------------
# Count Yes and No
# -----------------------------
yes_total = 0
no_total = 0

for row in data:
    if row[-1] == 'Yes':
        yes_total += 1
    else:
        no_total += 1

# -----------------------------
# Prior Probabilities
# -----------------------------
p_yes = yes_total / len(data)
p_no = no_total / len(data)

# -----------------------------
# Calculate Likelihoods
# -----------------------------
for i in range(len(test_sample)):

    feature_value = test_sample[i]

    yes_match = 0
    no_match = 0

    unique_values = []

    for row in data:

        if row[i] not in unique_values:
            unique_values.append(row[i])

        if row[i] == feature_value:
            if row[-1] == 'Yes':
                yes_match += 1
            else:
                no_match += 1

    # Number of unique values of the attribute
    vocab_size = len(unique_values)

    # Laplace Smoothing
    p_yes *= (yes_match + 1) / (yes_total + vocab_size)
    p_no *= (no_match + 1) / (no_total + vocab_size)

# -----------------------------
# Prediction
# -----------------------------
if p_yes > p_no:
    prediction = "Yes"
else:
    prediction = "No"

# -----------------------------
# Output
# -----------------------------
print("Probability of Yes =", round(p_yes, 6))
print("Probability of No  =", round(p_no, 6))
print("Prediction =", prediction)







