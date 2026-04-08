/**
 * predict command - calls Python predict subcommand
 */
import { spawn, SpawnOptions } from 'child_process';

export async function predictCommand(args: {
  input: string;
  output: string;
  model?: string;
  threshold?: number;
  jsonOutput?: boolean;
}): Promise<void> {
  const pythonCmd = process.platform === 'win32' ? 'python' : 'python3';
  const argsArr: string[] = [
    '-m', 'src.python.cli.main',
    'predict',
    '--input', args.input,
    '--output', args.output,
  ];

  if (args.model) {
    argsArr.push('--model', args.model);
  }
  if (args.threshold !== undefined) {
    argsArr.push('--threshold', args.threshold.toString());
  }

  return new Promise((resolve, reject) => {
    const options: SpawnOptions = { cwd: '..' };
    const proc = spawn(pythonCmd, argsArr, options);
    proc.stdout?.on('data', (data: Buffer) => process.stdout.write(data.toString()));
    proc.stderr?.on('data', (data: Buffer) => process.stderr.write(data.toString()));
    proc.on('close', (code: number | null) => {
      if (code === 0) resolve();
      else reject(new Error(`Predict command failed with code ${code}`));
    });
  });
}
