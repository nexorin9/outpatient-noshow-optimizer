/**
 * optimize command - calls Python optimize subcommand
 */
import { spawn, SpawnOptions } from 'child_process';

export async function optimizeCommand(args: {
  input: string;
  masterData: string;
  output: string;
  timeLimit?: number;
  departmentFilter?: string;
  maxCapacity?: number;
  minDepartments?: number;
  maxDaily?: number;
  jsonOutput?: boolean;
}): Promise<void> {
  const pythonCmd = process.platform === 'win32' ? 'python' : 'python3';
  const argsArr: string[] = [
    '-m', 'src.python.cli.main',
    'optimize',
    '--input', args.input,
    '--master-data', args.masterData,
    '--output', args.output,
  ];

  if (args.timeLimit !== undefined) {
    argsArr.push('--time-limit', args.timeLimit.toString());
  }
  if (args.departmentFilter) {
    argsArr.push('--department-filter', args.departmentFilter);
  }
  if (args.maxCapacity !== undefined) {
    argsArr.push('--max-capacity', args.maxCapacity.toString());
  }

  return new Promise((resolve, reject) => {
    const options: SpawnOptions = { cwd: '..' };
    const proc = spawn(pythonCmd, argsArr, options);
    proc.stdout?.on('data', (data: Buffer) => process.stdout.write(data.toString()));
    proc.stderr?.on('data', (data: Buffer) => process.stderr.write(data.toString()));
    proc.on('close', (code: number | null) => {
      if (code === 0) resolve();
      else reject(new Error(`Optimize command failed with code ${code}`));
    });
  });
}
