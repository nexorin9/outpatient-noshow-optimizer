/**
 * demo command - runs full pipeline with sample data
 */
import path from 'path';
import { predictCommand } from './predict';
import { optimizeCommand } from './optimize';
import { reportCommand } from './report';

export async function demoCommand(): Promise<void> {
  const demoDataDir = path.join(__dirname, '../../data/demo');
  const outputDir = path.join(__dirname, '../../demo_output');

  console.log('=== 门诊爽约预测与优化演示 ===\n');

  // Step 1: Generate predictions
  console.log('Step 1: 预测爽约概率...');
  await predictCommand({
    input: path.join(demoDataDir, 'sample_appointments.csv'),
    output: path.join(outputDir, 'predictions.csv'),
    model: path.join(__dirname, '../../models/noshow_model.pkl'),
  });

  // Step 2: Optimize schedule
  console.log('\nStep 2: 优化候诊窗口...');
  await optimizeCommand({
    input: path.join(outputDir, 'predictions.csv'),
    masterData: path.join(demoDataDir, 'sample_master.csv'),
    output: path.join(outputDir, 'optimal_slots.json'),
    timeLimit: 30,
  });

  // Step 3: Generate report
  console.log('\nStep 3: 生成分析报告...');
  await reportCommand({
    input: path.join(demoDataDir, 'sample_appointments.csv'),
    output: path.join(outputDir, 'noshow_report'),
    format: 'both',
    predictions: path.join(outputDir, 'predictions.csv'),
  });

  console.log('\n=== 演示完成 ===');
  console.log(`输出目录: ${outputDir}`);
}
