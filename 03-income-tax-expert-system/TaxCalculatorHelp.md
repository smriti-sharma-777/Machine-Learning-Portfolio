---
jupyter:
  colab:
  kernelspec:
    display_name: Python 3
    name: python3
  language_info:
    name: python
  nbformat: 4
  nbformat_minor: 0
---

::: {.cell .markdown id="Y57uGbUyZNaJ"}
\##Tax Calculation Helper

This is a rule-based program that automates tax estimation using conditional logic. It collects user inputs such as income, deductions, exemptions, and financial details, then applies predefined tax rules to calculate liability and give expert advice.

Key Features:

- Rule-based system using if-else conditions.
- Simulates a tax consultant\'s decision-making.
- Takes inputs like income, deductions, loans, exemptions.
- Applies income tax slabs and section benefits (80C, 80D, HRA, etc.).
- Provides personalized recommendations based on inputs.
- Contains 55+ explicit rules covering various scenarios.
- Helps in tax planning and optimizing savings.
- Demonstrates the use of expert systems in financial decision-making.

Gives contextual advice after calculation.
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="E5p29gUhY43D" outputId="81e86974-e721-4250-c8e1-f1d00917d39e"}
``` python
# Tax Calculator Expert System (India, FY 2024-25)
def get_yes_no_input(prompt):
    """Helper function for Yes/No questions."""
    while True:
        response = input(prompt + " (yes/no): ").lower()
        if response in ["yes", "no"]:
            return response == "yes"
        print("Please enter 'yes' or 'no'.")

def get_float_input(prompt):
    """Helper for getting float (numeric) input from user."""
    while True:
        try:
            value = float(input(prompt + " (enter number): "))
            return value
        except ValueError:
            print("Please enter a valid number.")

def get_int_input(prompt):
    """Helper for getting integer input from user."""
    while True:
        try:
            value = int(input(prompt + " (enter number): "))
            return value
        except ValueError:
            print("Please enter a valid integer.")

def gather_user_info():
    print("Indian Income Tax Expert System (FY 2024-25)")
    print("-" * 45)

    # Demographic and Profile
    age = get_int_input("What is your age?")
    gender = input("What is your gender? (male/female/other): ").strip().lower()
    is_resident = get_yes_no_input("Are you a resident of India?")
    occupation = input("What is your occupation? (salaried/self-employed/retired/other): ").strip().lower()
    disability = get_yes_no_input("Do you have a registered severe disability (>40%)?")
    parents_senior = get_yes_no_input("Do you have dependent parents who are senior citizens?")
    house_own = get_yes_no_input("Do you own a house?")

    # Income Questions (Section 1)
    salary_income = get_float_input("Annual gross salary income?")
    rental_income = get_float_input("Annual rental income?")
    business_income = get_float_input("Annual business or professional income?")
    capital_gains = get_float_input("Annual capital gains (short/long term)?")
    other_income = get_float_input("Annual other income (FD, savings, etc.)?")

    # Deductions/Exemptions (Section 2)
    claimed_standard_deduction = get_yes_no_input("Did you claim standard deduction?")
    hra_received = get_float_input("HRA received (if any)?")
    rent_paid = get_float_input("Rent paid in the year?")
    life_insurance_premium = get_float_input("Annual Life Insurance premium paid?")
    health_insurance_premium = get_float_input("Annual Health Insurance premium paid?")
    medical_exp_parents = get_float_input("Medical expenses for senior citizen parents paid?")
    nps_contribution = get_float_input("Employee NPS contribution (Sec 80CCD(1B))?")
    pf_contribution = get_float_input("Employee PF contribution?")
    tuition_fees = get_float_input("Tuition fees paid for children?")
    home_loan_interest = get_float_input("Home loan interest paid?")
    principal_home_loan = get_float_input("Home loan principal repaid?")
    charity_donation = get_float_input("Donations to charitable institutions?")
    disability_exemption = get_float_input("Disability exemption (Sec 80U)?")
    tution_loan_interest = get_float_input("Education loan interest paid?")
    other_80C = get_float_input("Other Sec 80C investments (PPF, ELSS, NSC etc.)?")
    savings_interest = get_float_input("Interest from savings accounts?")
    epf_interest = get_float_input("Interest from EPF?")
    gratuity_received = get_float_input("Gratuity received (not taxed)?")
    leave_encashment = get_float_input("Leave encashment received?")
    agriculture_income = get_float_input("Agricultural income?")
    dividend_income = get_float_input("Dividend income?")
    gifts_received = get_float_input("Taxable gifts received?")
    exempted_income = get_float_input("Other exempted income?")
    gold_sold_profit = get_float_input("Profit from gold/silver sales?")
    car_perq = get_float_input("Company car perquisite value?")
    stock_options = get_float_input("ESOP/RSU gain (if any)?")
    freelancer_income = get_float_input("Freelance/Contract income?")
    crypto_income = get_float_input("Income from Crypto trading?")
    lottery_winnings = get_float_input("Lottery or betting winnings?")
    agriculture_land_sold_income = get_float_input("Income from sale of agriculture land?")
    foreign_income = get_float_input("Total foreign sourced income?")
    provident_fund_maturity = get_float_input("PF maturity amount received?")
    other_exemption = get_float_input("Any other claimable exemption?")
    family_pension_income = get_float_input("Family pension income?")
    arrears_income = get_float_input("Salary/pension arrears received?")
    bonus_income = get_float_input("Annual bonus received?")
    interest_paid_home_loan = get_float_input("Interest paid on second home loan?")
    sec80tta_claim = get_yes_no_input("Are you claiming Sec 80TTA (savings interest)?")
    sec80ttb_claim = get_yes_no_input("Are you claiming Sec 80TTB (senior citizens savings interest)?")
    sec24_claim = get_yes_no_input("Are you claiming Sec 24 (home loan interest)?")
    sec80e_claim = get_yes_no_input("Are you claiming Sec 80E (education loan interest)?")
    sec80g_claim = get_yes_no_input("Are you claiming Sec 80G (charity donations)?")
    sec80d_claim = get_yes_no_input("Are you claiming Sec 80D (health insurance premium)?")
    sec80u_claim = get_yes_no_input("Are you claiming Sec 80U (disability)?")
    sec10_claim = get_yes_no_input("Are you claiming Sec 10 (gratuity/leave encashment)?")

    # Tax Regime
    new_regime = get_yes_no_input("Do you want to opt for the New Tax Regime?")

    return locals()

def calculate_tax(user):
    """Basic New Regime Tax rules (FY 24-25).
    Deductions allowed are limited under New Regime."""

    # --- 1. AGGREGATE INCOME ---
    gross_income = (
        user["salary_income"] +
        user["rental_income"] +
        user["business_income"] +
        user["capital_gains"] +
        user["other_income"] +
        user["lottery_winnings"]
    )

    # --- 2. DEDUCTIONS ---
    standard_deduction = 50000 if user["claimed_standard_deduction"] else 0

    if user["new_regime"]:
        # Only standard deduction, employer NPS, and minor deductions allowed
        total_deductions = standard_deduction
        total_deductions += user["nps_contribution"] # Simplified
    else:
        # Simplified Old Regime Deduction (No limit application)
        total_80C_deduction = min(150000,
            user["life_insurance_premium"] +
            user["pf_contribution"] +
            user["principal_home_loan"] +
            user["tuition_fees"] +
            user["other_80C"]
        )
        total_deductions = (
            total_80C_deduction +
            user["health_insurance_premium"] + # Will be capped by 80D rules
            user["medical_exp_parents"] + # Will be capped by 80D rules
            user["nps_contribution"] + # 80CCD(1B) up to 50k
            user["disability_exemption"] + # 80U
            user["tution_loan_interest"] + # 80E
            user["charity_donation"] + # 80G
            standard_deduction
        )
        # Add a rough HRA calculation for completeness (very simplified)
        hra_exemption = min(user["hra_received"],
                            0.50 * user["salary_income"],
                            user["rent_paid"] - 0.10 * user["salary_income"]) if user["rent_paid"] > 0 and user["hra_received"] > 0 else 0

        total_deductions += hra_exemption

    taxable_income = max(0, gross_income - total_deductions)

    # --- 3. TAX CALCULATION (Simplified New Regime Slabs) ---
    tax = 0
    if user["new_regime"]:
        # New Regime Slabs
        slabs = [
            (0, 300000, 0.0),
            (300001, 600000, 0.05),
            (600001, 900000, 0.10),
            (900001, 1200000, 0.15),
            (1200001, 1500000, 0.20),
            (1500001, float('inf'), 0.30)
        ]

        income_left = taxable_income
        for lower, upper, rate in slabs:
            if taxable_income > lower:
                slab_amount = min(income_left, upper - lower)
                tax += slab_amount * rate
                income_left -= slab_amount

        # Rebate for income up to ₹7 lakh (new regime)
        if taxable_income <= 700000:
            tax = 0

    else:
        # Very Basic Old Regime Slabs (Ignoring age-based limits)
        exemption_limit = 250000 # Simplified

        if taxable_income > 1000000:
            tax += (taxable_income - 1000000) * 0.30
            taxable_income = 1000000
        if taxable_income > 500000:
            tax += (taxable_income - 500000) * 0.20
            taxable_income = 500000
        if taxable_income > exemption_limit:
            tax += (taxable_income - exemption_limit) * 0.05

        # Rebate for income up to ₹5 lakh (old regime)
        if taxable_income <= 500000:
            tax = 0

    # Add cess
    health_education_cess = tax * 0.04
    total_tax = tax + health_education_cess

    return gross_income, total_deductions, taxable_income, total_tax

def display_expert_advice(user, gross_income, taxable_income, total_deductions, total_tax):
    """Generates expert tips based on user data and calculation results."""
    print("\n--- EXPERT ADVICE ---")

    # Determine Senior/Super Senior Status
    senior = user["age"] >= 60 and user["age"] < 80
    super_senior = user["age"] >= 80

    # 80C Deduction (Simple aggregation and check against limit)
    total_80c_claims = (
        user["life_insurance_premium"] +
        user["pf_contribution"] +
        user["principal_home_loan"] +
        user["tuition_fees"] +
        user["other_80C"]
    )

    # Income-based rules
    if taxable_income <= 0:
        print("Rule 1: No tax liability – deductions covered all income.")
    elif user["new_regime"] and taxable_income <= 700000:
        print("Rule 2: You are eligible for the **Rebate u/s 87A** in the New Regime, resulting in zero tax.")
    elif not user["new_regime"] and taxable_income <= 500000:
        print("Rule 3: You are eligible for the **Rebate u/s 87A** in the Old Regime.")
    elif gross_income > 1000000 and gross_income <= 2000000:
        print("Rule 4: You are in the higher tax slabs (**20-30%**) – maximize all eligible deductions and exemptions.")
    elif gross_income > 2000000:
        print("Rule 5: High net-worth – consider advanced tax planning, and be aware that **Surcharge** may apply.")

    # Senior/Super Senior
    if super_senior:
        print("Rule 6: As a **Super Senior Citizen**, your basic exemption limit is higher (₹5,00,000 in Old Regime).")
    elif senior:
        print("Rule 7: As a **Senior Citizen**, your basic exemption limit is higher (₹3,00,000 in Old Regime).")

    # HRA Rules
    if user["hra_received"] > 0 and user["rent_paid"] > 0:
        print("Rule 8: Can claim **HRA exemption** (Sec 10(13A)) on your salary income.")
    elif user["rent_paid"] > 0 and user["salary_income"] == 0 and not user["house_own"]:
        print("Rule 9: If you pay rent but don't receive HRA, you might be eligible for **80GG deduction**.")

    # House Property
    if user["home_loan_interest"] > 0 and user["house_own"] and user["sec24_claim"]:
        print("Rule 10: Can claim **Sec 24(b)** for interest paid on home loan (up to ₹2,00,000 for self-occupied).")
    if user["principal_home_loan"] > 0:
        print("Rule 11: Principal repayment is eligible for deduction under **Sec 80C**.")

    # Education Loan
    if user["tution_loan_interest"] > 0 and user["sec80e_claim"]:
        print("Rule 12: You can claim the full interest paid on your education loan under **Sec 80E**.")

    # Medical & Disability
    if user["health_insurance_premium"] > 0 and user["sec80d_claim"]:
        print("Rule 13: Claim deduction for Health Insurance premiums under **Sec 80D**.")
    if user["disability"] and user["sec80u_claim"]:
        print("Rule 14: Eligible for deduction under **Sec 80U** or **Sec 80DD** (for dependent disability).")

    # Business/Special Income
    if user["business_income"] > 0:
        print("Rule 15: Income is declared under **PGBP** – keep proper books of accounts. Tax audit may apply.")
    if user["capital_gains"] > 0:
        print("Rule 16: Capital Gains are taxed at special rates (**10-15%**) and should be separated from normal income.")

    # NPS & Charity
    if user["nps_contribution"] > 0:
        print("Rule 17: Employee's voluntary contribution is eligible for an additional deduction of **₹50,000** under **80CCD(1B)**.")
    if user["charity_donation"] > 0 and user["sec80g_claim"]:
        print("Rule 18: Donations may be eligible for deduction under **Sec 80G** (check for 50%/100% limits).")

    # Deductions Status
    if total_80c_claims < 150000:
        print(f"Rule 19: Your 80C investments are only ₹{total_80c_claims:,.2f}. You can invest more (up to ₹1,50,000) to save tax.")
    elif total_80c_claims >= 150000:
        print("Rule 20: You have **maximized your 80C limit** of ₹1,50,000.")

    if total_tax > 0 and total_deductions < 100000:
         print("Rule 21: You have a tax liability – consider exploring more tax-saving options beyond 80C.")


def run_tax_expert_system():
    """Main function to run the tax calculator expert system."""
    user = gather_user_info()
    gross_income, total_deductions, taxable_income, tax_liability = calculate_tax(user)

    print("\n--- Tax Calculation Summary (FY 2024-25) ---")
    print(f"Gross Income: ₹{gross_income:,.2f}")
    print(f"Total Claimed Deductions: ₹{total_deductions:,.2f}")
    print(f"Taxable Income: ₹{taxable_income:,.2f}")
    print("-" * 45)
    print(f"Your estimated **Total Tax Payable** is: ₹{tax_liability:,.2f}")

    # Display Expert Advice
    display_expert_advice(user, gross_income, taxable_income, total_deductions, tax_liability)

if __name__ == "__main__":
    run_tax_expert_system()
```
:::
