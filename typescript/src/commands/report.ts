/**
 * report command - generates noshow analysis report
 */
import { spawn, SpawnOptions } from 'child_process';

export async function reportCommand(args: {
  input: string;
  output: string;
  format?: 'html' | 'json' | 'csv' | 'both';
  predictions?: string;
  jsonOutput?: boolean;
}): Promise<void> {
  const pythonCmd = process.platform === 'win32' ? 'python' : 'python3';
  const argsArr: string[] = [
    '-m', 'src.python.cli.main',
    'report',
    '--input', args.input,
    '--output', args.output,
  ];

  if (args.format) {
    argsArr.push('--format', args.format);
  }
  if (args.predictions) {
    argsArr.push('--predictions', args.predictions);
  }

  return new Promise((resolve, reject) => {
    const options: SpawnOptions = { cwd: '..' };
    const proc = spawn(pythonCmd, argsArr, options);
    proc.stdout?.on('data', (data: Buffer) => process.stdout.write(data.toString()));
    proc.stderr?.on('data', (data: Buffer) => process.stderr.write(data.toString()));
    proc.on('close', (code: number | null) => {
      if (code === 0) resolve();
      else reject(new Error(`Report command failed with code ${code}`));
    });
  });
}
