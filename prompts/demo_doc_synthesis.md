# Demo document synthesis prompts (committed for provenance)

The demo documents in `demos/` are **fictional, LLM-synthesised** policy texts (no real company, no real policy).
They were written by Claude (an AI assistant) in the session that built this project, from the prompts below, and then
rendered to PDF where noted by `scripts/make_demo_pdfs.py`. Numbers were chosen to be distinctive so that facts can be
checked exactly. They are NOT legal or HR advice.

## HR demo (shore staff of a fictional shipping company, "Meridian Maritime Services")
Prompt 1: "Write a realistic annual-leave and absence policy for shore-based staff of a mid-size shipping company. Use markdown
headings. Include entitlement in working days, carry-forward cap and deadline, notice periods by request length, manager response
time, a peak-season cap, sick-leave notification time and pay bands, parental and compassionate leave, and public holidays. Every
rule must contain at least one concrete number. Avoid pronoun-led sentences." -> `hr_policy/docs/leave_policy.md`
Prompt 2: "Write a hybrid/remote-working policy (PDF) covering eligibility, minimum office days, approval, working abroad limits,
allowances, core hours, overtime compensation and data security. Concrete numbers in every section." -> `hybrid_work_policy.pdf`
Prompt 3: "Write a plain-text travel and expenses policy with approval lead times, flight/hotel limits, meal allowances, claim deadlines,
receipt threshold, reimbursement time, learning budget." -> `expenses_and_travel_policy.txt`
Prompt 4: "Write a grievance and disciplinary procedure with response deadlines, appeal windows and warning durations." ->
`grievance_and_disciplinary_procedure.md`
Design note: several documents deliberately share vocabulary (approval, notice, department head, working days) so that
multi-document questions and retrieval confusion are genuinely possible.

## Procurement demo (ship spares for a fleet)
Prompt 5: "Generate a 24-row CSV catalogue of ship spare parts with columns part_id, description, category, supplier,
unit_price_usd, lead_time_days, stock_qty, min_order_qty, criticality. Three fictional suppliers. Include two rows with
stock 0." -> `maritime_procurement/docs/spares_catalogue.csv`
Prompt 6: "Write a master supply agreement (PDF) for those suppliers: payment terms, early-payment discount, warranty, returns and
restocking fee, late-delivery penalties, price validity and handling charges." -> `supplier_terms_agreement.pdf`
Prompt 7: "Write a fleet spares procurement policy (markdown): approval thresholds, critical spares minimum stock, emergency purchases,
requisition lead times, certificates, supplier evaluation." -> `procurement_policy.md`
Prompt 8: "Write a plain-text urgent-orders and logistics guide: express vs sea freight, delivery to vessels, customs documents,
inspection on receipt, stock visibility." -> `urgent_orders_and_logistics.txt`
