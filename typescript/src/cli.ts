/**
 * yargs-based CLI entry point for outpatient-noshow-optimizer
 */
import yargs, { Arguments, Argv } from 'yargs';
import { predictCommand } from './commands/predict';
import { optimizeCommand } from './commands/optimize';
import { reportCommand } from './commands/report';
import { serveCommand } from './commands/serve';

// CLI version
const VERSION = '1.0.0';

/**
 * Build the yargs parser
 */
function buildCli(): Argv {
  return yargs
    .scriptName('noshow')
    .version(VERSION)
    .usage('$0 <command> [options]')
    .help()
    .alias('h', 'help')
    .alias('v', 'version')
    .demandCommand(1, '请指定一个命令')
    .command(
      'predict',
      '预测患者爽约概率（调用 Python 预测模型）',
      (yargs) => {
        return yargs
          .option('input', {
            alias: 'i',
            type: 'string',
            description: '输入预约数据 CSV 文件路径',
            demandOption: true,
          })
          .option('output', {
            alias: 'o',
            type: 'string',
            description: '输出预测结果文件路径',
            demandOption: true,
          })
          .option('model', {
            alias: 'm',
            type: 'string',
            description: '模型文件路径（默认: models/noshow_model.pkl）',
          })
          .option('threshold', {
            alias: 't',
            type: 'number',
            description: '爽约概率阈值（默认: 0.5）',
          })
          .option('json-output', {
            type: 'boolean',
            description: '以 JSON 格式输出',
            default: false,
          });
      },
      async (argv: Arguments) => {
        try {
          await predictCommand({
            input: argv.input as string,
            output: argv.output as string,
            model: argv.model as string | undefined,
            threshold: argv.threshold as number | undefined,
            jsonOutput: argv['json-output'] as boolean,
          });
          console.log('预测完成');
        } catch (error) {
          console.error('预测失败:', error);
          process.exit(1);
        }
      }
    )
    .command(
      'optimize',
      '优化候诊窗口排班（CP-SAT 约束求解）',
      (yargs) => {
        return yargs
          .option('input', {
            alias: 'i',
            type: 'string',
            description: '输入预测结果 CSV 文件路径',
            demandOption: true,
          })
          .option('master-data', {
            alias: 'd',
            type: 'string',
            description: '科室/医生主数据 CSV 文件路径',
            demandOption: true,
          })
          .option('output', {
            alias: 'o',
            type: 'string',
            description: '输出优化结果文件路径',
            demandOption: true,
          })
          .option('time-limit', {
            alias: 'l',
            type: 'number',
            description: 'CP-SAT 超时秒数（默认: 30）',
          })
          .option('department-filter', {
            alias: 'f',
            type: 'string',
            description: '只优化指定科室（多个用逗号分隔）',
          })
          .option('max-capacity', {
            alias: 'c',
            type: 'number',
            description: '单时段最大候诊人数（默认: 20）',
          })
          .option('min-departments', {
            type: 'number',
            description: '每时段最少开诊科室数（默认: 1）',
          })
          .option('max-daily', {
            type: 'number',
            description: '每日每科最多预约数（默认: 100）',
          })
          .option('json-output', {
            type: 'boolean',
            description: '以 JSON 格式输出',
            default: false,
          });
      },
      async (argv: Arguments) => {
        try {
          await optimizeCommand({
            input: argv.input as string,
            masterData: argv['master-data'] as string,
            output: argv.output as string,
            timeLimit: argv['time-limit'] as number | undefined,
            departmentFilter: argv['department-filter'] as string | undefined,
            maxCapacity: argv['max-capacity'] as number | undefined,
            minDepartments: argv['min-departments'] as number | undefined,
            maxDaily: argv['max-daily'] as number | undefined,
            jsonOutput: argv['json-output'] as boolean,
          });
          console.log('优化完成');
        } catch (error) {
          console.error('优化失败:', error);
          process.exit(1);
        }
      }
    )
    .command(
      'report',
      '生成爽约分析报告',
      (yargs) => {
        return yargs
          .option('input', {
            alias: 'i',
            type: 'string',
            description: '输入预测结果 CSV 文件路径',
            demandOption: true,
          })
          .option('output', {
            alias: 'o',
            type: 'string',
            description: '输出报告文件路径（不含扩展名）',
            demandOption: true,
          })
          .option('format', {
            alias: 'f',
            type: 'string',
            choices: ['html', 'json', 'csv', 'both'],
            description: '报告格式（默认: both）',
          })
          .option('predictions', {
            alias: 'p',
            type: 'string',
            description: '预测结果文件路径',
          })
          .option('json-output', {
            type: 'boolean',
            description: '以 JSON 格式输出',
            default: false,
          });
      },
      async (argv: Arguments) => {
        try {
          await reportCommand({
            input: argv.input as string,
            output: argv.output as string,
            format: argv.format as 'html' | 'json' | 'csv' | 'both' | undefined,
            predictions: argv.predictions as string | undefined,
            jsonOutput: argv['json-output'] as boolean,
          });
          console.log('报告生成完成');
        } catch (error) {
          console.error('报告生成失败:', error);
          process.exit(1);
        }
      }
    )
    .command(
      'serve',
      '启动 Web 可视化看板',
      (yargs) => {
        return yargs
          .option('port', {
            alias: 'p',
            type: 'number',
            description: '服务端口（默认: 3000）',
          })
          .option('static-dir', {
            alias: 's',
            type: 'string',
            description: '静态文件目录',
          });
      },
      async (argv: Arguments) => {
        try {
          await serveCommand({
            port: argv.port as number | undefined,
            staticDir: argv['static-dir'] as string | undefined,
          });
        } catch (error) {
          console.error('服务启动失败:', error);
          process.exit(1);
        }
      }
    )
    .command(
      'demo',
      '使用示例数据演示全流程',
      () => {},
      async () => {
        try {
          // Run full demo pipeline
          const { demoCommand } = await import('./commands/demo');
          await demoCommand();
          console.log('演示完成');
        } catch (error) {
          console.error('演示失败:', error);
          process.exit(1);
        }
      }
    )
    .epilog('门诊爽约预测与候诊窗口优化系统 v' + VERSION);
}

// Parse and execute
buildCli().parse();
