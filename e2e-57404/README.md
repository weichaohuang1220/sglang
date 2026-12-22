# PR 57404 第三版的 GPU 验证：启动时定一次分块

不属于 PR，只在验证用的分支上。

## 租机器

RunPod，2 张 RTX 4090，筛选 CUDA 13.0，模板 "PyTorch 2.15.0 · CUDA 13.0.0 · Ubuntu 24.04"，Container Disk 100 GB。

## 启动：在 pod 的 Web Terminal 粘贴这一行

```
rm -rf /root/s57404 /root/e2e57404/results /root/e2e57404/logs; cd /root && git clone -q --depth 1 -b claude/project-thread-79de0j https://github.com/weichaohuang1220/sglang.git s57404 && (setsid nohup bash s57404/e2e-57404/run.sh >> /root/run57404.out 2>&1 < /dev/null &) ; sleep 5; tail -n 30 -f /root/run57404.out
```

Ctrl+C 只停止查看，任务继续跑。重新查看：`tail -n 30 -f /root/run57404.out`

中断了可以再粘贴一次，已完成的步骤会跳过。

## 时间

安装和下载约 10 分钟，所有步骤约 70 分钟。

## 跑完以后

1. `cat /root/e2e57404/results/SUMMARY.md`，把内容贴给我。
2. 完整结果在 `/root/e2e57404/results.tgz`。
3. Terminate pod。

## 跑了什么

- 低显存，Qwen3.5-4B，issue 里的 echo+logprobs 请求：
  - TP1，`--mem-fraction-static 0.80`，剩余显存和 issue 接近。
  - TP1 和 TP2，调到剩约 2.3 GiB。
  - main 应该 OOM 退出，新代码应该正常返回，并且日志里有缩小分块的警告。
- 显存够的时候：main 和新代码的 logprob 必须完全一样，新代码不能缩小分块。
- LoRA 在 lm_head 上，3000 行分两次算：main 和新代码必须完全一样。
- bot 要的 benchmark：`sglang.benchmark.server_traffic`，也就是 `sglang.benchmark.serving` 的新名字。随机数据，输入 3000、输出 64，流式，返回 prompt logprob，并发 1 和 128，main 和新代码各跑 2 轮。另外在 0.80 下只跑新代码，看缩小分块的代价。
- 相关单元测试在 GPU 上跑一遍。
- 最后探测一下：只跑新代码，剩 1.5 和 1.0 GiB 显存时还能不能撑住。这个不放进 PR 的表格。
