# Phase 4A — P5 (`abstention_guard`) GSM8K(64) Drift Diagnostic on `Qwen/Qwen3.5-4B`
- Base GSM8K(64): `53/64 (82.8%)` | `+P1..P5` GSM8K(64): `49/64 (76.6%)` | Net delta: `-6.2pp`
- Flipped Base-Correct -> Patched-Wrong: `5` | Flipped Base-Wrong -> Patched-Correct: `1`

## Items Flipped From Correct (Base) to Incorrect (`+P1..P5`)

- **`gsm8k_test_2`** | gold=`70000` | pred=`120` | category=`truncation` | toks=`512`
  - snippet: `To find the profit Josh made, we need to determine his total cost and the final selling price of the house.  **Step 1: Calculate the total cost of the house.** Josh bought the house for $\$80,000$ and spent $\$50,000$ on repairs. $$ \text{Total Cost} = \text{Purchase Price} + \te`
- **`gsm8k_test_24`** | gold=`26` | pred=`6.50` | category=`truncation` | toks=`512`
  - snippet: `To find the original price of the book, we can follow these steps:  **Step 1: Understand the relationship between the discounted price and the original price.** The problem states that Kyle bought the book for $\$19.50$ with a $25\%$ discount. This means the price he paid represe`
- **`gsm8k_test_37`** | gold=`2` | pred=`15` | category=`truncation` | toks=`512`
  - snippet: `To solve this problem, we will break it down into logical steps: calculating the total money earned, determining the total money spent, finding the remaining cash, and finally calculating how many lego sets are left.  **Step 1: Calculate the total money John earned from selling t`
- **`gsm8k_test_45`** | gold=`104` | pred=`**` | category=`truncation` | toks=`512`
  - snippet: `Here is the step-by-step solution to the problem:  **Step 1: Determine the number of articles written on Monday.** The problem states that Meredith wrote 5 articles on Monday. $$ \text{Articles}_{\text{Mon}} = 5 $$  **Step 2: Determine the number of articles written on Tuesday.**`
- **`gsm8k_test_63`** | gold=`1596` | pred=`840` | category=`truncation` | toks=`512`
  - snippet: `To find the total amount Aleena paid for the streaming service by the end of the year, we will break the problem down into logical steps based on the pricing structure described.  **Step 1: Calculate the cost for the first half of the year.** The problem states that the company c`
