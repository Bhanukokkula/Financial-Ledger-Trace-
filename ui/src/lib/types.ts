export interface SourceCell {
  cell_id: string;
  ticker: string;
  label: string;
  value: number;
  unit: string;
  statement: string;
  fiscal_year: number;
  period_start: string | null;
  period_end: string;
}

export interface VerificationChecks {
  checks: Record<string, boolean>;
  reasons: string[];
}

export interface AskResponse {
  question: string;
  code: string | null;
  status: "confirmed" | "abstain";
  final_answer: number | null;
  raw_sandbox_answer: number | null;
  abstain_reason: string | null;
  source_cells: SourceCell[];
  verification: VerificationChecks;
}
