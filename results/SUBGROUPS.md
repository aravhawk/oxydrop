# Subgroup note

The Hoffman 2022 source repository documents per-person ethnicity, age, sex and a skin-tone colour in its `subject_info` fields. Those per-person values are not republished here. This release keeps only the cohort-level summary needed to interpret the evidence: six adults aged 20 to 34, three women and three men, with one participant documented as Black and five as White. The source provides no Fitzpatrick or Monk score.

Held-out TINY accuracy across the six people ranges from 0.775 to 0.917 (median 0.882). Person-level performance remains available without demographic fields in `results/table_b_per_person.csv`; it is not joined to age, sex, ethnicity, skin tone or subject identifiers here.

**What this does and does not show.** With only one Black participant and five White participants, per-person differences cannot be attributed to skin tone, sex or age, and no subgroup or fairness claim is made. Not documented anywhere in the repository: BMI, hand size, nail polish, perfusion at rest, medications, or any clinical history. Dataset-wide caveats: one phone (Nexus 6P), fingertip only, controlled FiO2 protocol.
