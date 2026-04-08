/**
 * Node.js CLI entry point for outpatient-noshow-optimizer
 */
import { predictCommand } from './commands/predict';
import { optimizeCommand } from './commands/optimize';
import { reportCommand } from './commands/report';
import { serveCommand } from './commands/serve';

export { predictCommand, optimizeCommand, reportCommand, serveCommand };

// Re-export types
export interface PredictionResult {
  patient_id: string;
  department: string;
  doctor: string;
  noshow_probability: number;
}

export interface OptimizationResult {
  department: string;
  time_slot: string;
  recommended_slots: number;
  expected_attendance: number;
}

export interface ReportSummary {
  total_appointments: number;
  noshow_rate: number;
  department_rankings: Array<{
    department: string;
    noshow_rate: number;
    total_appointments: number;
  }>;
  high_risk_patients: Array<{
    patient_id: string;
    noshow_probability: number;
    department: string;
  }>;
}
