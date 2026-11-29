# Historical E5-base smoke run with incorrect budget counts

The JSON and CSV files preserve the original output. Use this run to trace the context-budget bug. For Evidence Recall at 400 and 800 tokens, cite the [corrected smoke run](../upgraded_smoke_e5base_budget_fixed_20261129).

The budget tokenizer cut the sequence used for counting at 128 tokens. Recounting the stored contexts with truncation disabled found a token-count mismatch in all 230 question, method and budget combinations. Of those, 184 exceeded their assigned budget.

The similarly named [earlier smoke run](../upgraded_smoke_e5base_20261129) is a separate artifact. Its 230 saved counts matched on recount and all contexts met their assigned budgets.
