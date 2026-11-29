# ผลการทดลอง Batched RAG Retrieval บน Colab T4

28 พฤศจิกายน 2026 · [Notebook สำหรับทำซ้ำ](notebooks/gpu-term-project.ipynb) · [ผลดิบ กราฟ และโปรไฟล์รอบล่าสุด](rag-full-20261128T092057661957Z.zip)

## ผลหลัก

- **ผลการค้นหาถูกต้อง** ทุกเวอร์ชันให้ top-10 ตามลำดับตรงกับ CPU ในทุก query ที่ทดสอบ ค่าคลาดเคลื่อนของคะแนนสูงสุดใน benchmark เท่ากับ **2.31 × 10⁻⁷** และ V5 คืน IDs กับคะแนนตรงกับ CPU top-k เมื่อใช้คะแนนจาก V4 ชุดเดียวกัน
- **Scoring ที่เร็วที่สุดขึ้นกับ batch** ในรอบล่าสุด V2 เหมาะกับ B=1, V4 เร็วที่สุดในกลุ่ม custom ที่ B=4 และ V3 เร็วที่สุดที่ B=16/64 ที่ B=64 V3 ใช้ **15.49 ms** เทียบกับ V1 ที่ **450.48 ms** หรือประมาณ **29.1×** จากอัตราส่วนมัธยฐาน
- **GPU top-k ช่วยลดเวลาค้นหารวม** ที่ B=64 การเปลี่ยนจาก V4 เป็น V5 ลด retrieval จาก **54.71 เป็น 34.05 ms** หรือ **1.61×** จาก trials ที่จับคู่กัน โดยใช้ scoring kernel เดียวกัน และส่งผลกลับ CPU จาก **25.6 MB เหลือ 5.12 KB**

## วิธีทดลองและการตรวจผล

งานนี้วัด exact retrieval จาก synthetic embeddings แบบ FP32 ที่ L2-normalize แล้ว แต่ละ query ทำ dot product กับทุก chunk และคืน top-10 รันบน **Tesla T4 15 GiB, CUDA Toolkit 13.0** ใช้ corpus คงที่ **100,000 chunks × 1,024 มิติ**, B = 1, 4, 16, 64 และ seed 393 ทุกวิธีใช้ input ชุดเดียวกันต่อ batch

| เวอร์ชัน | Scoring | Selection |
|---|---|---|
| V0 | C++ sequential CPU | CPU top-k |
| V1 | CUDA หนึ่ง thread ต่อคู่ query–chunk | CPU top-k |
| V2 | หนึ่ง warp ต่อคู่ แบ่งมิติแล้วรวมด้วย shuffle | CPU top-k |
| V3 | หนึ่ง thread ต่อ score และใช้ corpus/query tiles ใน shared memory | CPU top-k |
| V4 | หนึ่ง warp ต่อ chunk ใช้ค่า embedding ใน register ซ้ำกับ query tile | CPU top-k |
| V5 | ใช้ scoring kernel ตัวเดียวกับ V4 | เลือก local top-k และ merge บน GPU |
| cuBLAS | FP32 SGEMM หนึ่งครั้งต่อ batch เป็น library reference | CPU top-k |

- **Benchmark** มี 28 configurations, warm-up 2 รอบ และวัด 5 รอบต่อ configuration รวม **140 trials** ตารางเวลาใช้ค่ามัธยฐานหน่วย ms ต่อ batch ส่วน paired speedup คือมัธยฐานของอัตราส่วนเวลาจาก trials ที่จับคู่ตามลำดับการวัด
- **ขอบเขตเวลา** GPU scoring วัดด้วย CUDA events ส่วน retrieval รวมวัดตั้งแต่ query vectors พร้อมบน host จนได้ top-k บน host รวม transfers และ selection การโหลด corpus ขึ้น GPU ครั้งแรกอยู่นอกช่วงจับเวลา
- **Correctness** ตรวจ scores กับ CPU โดยใช้ FP64 reference ใน fixtures และใช้ tolerance `atol=1e-5, rtol=1e-4` ชุดทดสอบครอบคลุมคะแนนติดลบ คะแนนเท่ากัน N < K มิติไม่ลงตัว และ partition สุดท้ายไม่เต็ม ใช้ ID น้อยกว่าเมื่อคะแนนเท่ากัน
- **Reproducibility** รอบล่าสุดรันผ่าน `Runtime → Run all` และเก็บ **8 Nsight Compute profiles** แยกจากการจับเวลาปกติ CUDA source และ hashes ของ corpus/queries ตรงกับรอบตรวจซ้ำก่อนหน้า ผล `correctness.csv` และ `agreement.csv` ตรงกันทุกแถว

## 1. Scoring เร็วขึ้นเพราะอะไร

| Batch | V0 CPU | V1 Naive | V2 Warp | V3 Tiled | V4 Combined | V5 | cuBLAS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 141.35 | 7.24 | **1.56** | 6.74 | 2.24 | 2.25 | 1.66 |
| 4 | 530.65 | 36.91 | 6.19 | 8.84 | **2.70** | 2.70 | 2.83 |
| 16 | 2,130.71 | 146.15 | 24.70 | **9.17** | 10.12 | 9.94 | 3.38 |
| 64 | 8,689.74 | 450.48 | 98.21 | **15.49** | 32.92 | 33.02 | 3.39 |

ตัวหนาคือ custom scorer ที่เร็วที่สุดในแถวเมื่อเทียบ V1–V4 V5 ใช้ scorer เดียวกับ V4 และวัดแยกในเส้นทาง retrieval ของ V5

**Data parallelism และ SIMT (Week 1–4).** แต่ละคู่ query–chunk เป็น dot product อิสระ V1 กระจายคู่เหล่านี้ให้ GPU ทำพร้อมกัน ที่ B=64 จึงลด scoring จาก **8,689.74 เป็น 450.48 ms** หรือประมาณ **19.3×** แม้แต่ละ thread ยังสะสมคะแนนตามมิติทีละค่า

**Coalescing และ warp reduction (Week 4, 7, 9).** ที่มิติเดียวกัน lanes ของ V1 อ่านคนละ chunk และข้ามทีละ 4,096 bytes ส่วน V2 ให้ lanes อ่านมิติติดกันของ chunk เดียวกันแล้วใช้ shuffle รวม partial sums ที่ B=16 เวลาลดจาก **146.15 เป็น 24.70 ms** และ DRAM bytes ต่อ score ลดลงประมาณ **64%** การเปลี่ยนนี้รวมทั้งรูปแบบการอ่านและการแบ่งงาน dot product ภายใน warp

**Shared memory และการใช้ข้อมูลซ้ำ (Week 5–6, 9).** V3 ใช้ query tile 16 แถว ที่ B=1 มี query เดียวให้ใช้ tile และยังมีต้นทุนโหลดข้อมูลกับรอ barrier ที่ B=16 หลาย queries ใช้ corpus tile ร่วมกันได้ ผลคือ V3 เร็วกว่า V2 ใน batch ใหญ่ สำหรับ V4 การใช้ tile 4 queries กับ warp ต่อ chunk ให้ผลดีที่ B=4 แต่ที่ B=64 V3 เร็วกว่า การเปรียบเทียบ V3/V4 เปลี่ยนทั้ง tile size และ mapping จึงบอกผลของการรวมเทคนิคในสอง implementation นี้

### หลักฐานจาก Roofline และ Nsight Compute (Week 9–10)

ที่ B=16 ประมาณ DRAM bytes ต่อ score จาก bandwidth และ duration ใน ncu report เดียวกัน แล้วใช้ useful work ประมาณ 2,048 FLOP/score คำนวณ arithmetic intensity ส่วนเวลา scoring ด้านขวาวัดจาก benchmark ปกติ

| Kernel | DRAM bytes/score | Useful FLOP/byte | DRAM GB/s | Scoring (ms) |
|---|---:|---:|---:|---:|
| V1 Naive | 13,314 | 0.154 | 145.8 | 146.15 |
| V2 Warp | 4,821 | 0.425 | 312.4 | 24.70 |
| V3 Tiled | 513 | 3.99 | 89.6 | 9.17 |
| V4 Combined | 1,554 | 1.32 | 232.8 | 10.12 |

V2 เพิ่ม bandwidth ที่ใช้ได้และลดข้อมูลที่ต้องย้ายต่อคะแนน ส่วน V3 เร็วขึ้นต่อแม้ GB/s ต่ำลง เพราะย้ายข้อมูลต่อคะแนนน้อยกว่ามาก **ข้อสรุปจาก Roofline คือการลด DRAM traffic เพิ่ม arithmetic intensity ได้** ประสิทธิภาพจริงยังขึ้นกับ cache, scheduler และต้นทุน synchronization ด้วย

### ผลที่ไม่เป็นไปตามสมมติฐานและการตรวจหาสาเหตุ

**สมมติฐานเดิม** การรวม warp reduction กับ tiling ใน V4 น่าจะรักษาประโยชน์ของการใช้ข้อมูลซ้ำจาก V3 พร้อมกับเร่ง dot product แต่ที่ **B=64** V4 ใช้ **32.92 ms** เทียบกับ **15.49 ms** ของ V3 หรือ **2.13×** ของเวลา V3 มัธยฐานของอัตราส่วนจาก trials ที่จับคู่ก็เท่ากับ **2.13×** และ V4 ใช้เวลามากกว่า V3 ทั้ง 5 คู่ในรอบนี้ ส่วนที่ B=4 V4 เร็วกว่า V3 สมมติฐานจึงใช้ได้กับบาง batch เท่านั้น

| สิ่งที่ตรวจ | หลักฐาน | สิ่งที่อธิบายได้ |
|---|---|---|
| **ใช้ embedding ซ้ำได้น้อยลง** | โค้ด V3 ใช้ tile **16 chunks × 16 queries** ส่วน V4 ใช้ **8 chunks × 4 queries** ที่ B=64 แต่ละ chunk ถูกอ่านโดย 4 กลุ่ม query ใน V3 และ 16 กลุ่มใน V4 ตามการแบ่ง block | V4 ขออ่าน corpus ซ้ำประมาณ **4×** ตามแบบจำลองจากโค้ดก่อนคิด cache ค่านี้เป็นจำนวนการอ่านตาม mapping ส่วน DRAM traffic จริงขึ้นกับ cache ด้วย |
| **Traffic ที่วัดได้สอดคล้องกับ mapping** | ที่ B=16 ncu วัดได้ประมาณ **513 bytes/score** ใน V3 และ **1,554 bytes/score** ใน V4 หรือประมาณ **3.0×** แม้ V4 ใช้ DRAM bandwidth ได้สูงกว่า (**232.8 เทียบกับ 89.6 GB/s**) | หลักฐานชี้ว่าการใช้ corpus ซ้ำได้น้อยลงเป็นสาเหตุที่มีน้ำหนัก V4 ดึงข้อมูลได้เร็วกว่าในหน่วย GB/s แต่ต้องย้ายข้อมูลต่อคะแนนมากกว่า จึงได้ arithmetic intensity ต่ำกว่า |
| **มีต้นทุน synchronization เพิ่มเติม** | ที่ B=16 ทั้งคู่ใช้ 256 threads/block แต่ grid ของ V4 ใหญ่กว่า **8×** (50,000 เทียบกับ 6,250 blocks) ค่า barrier stalls ต่อ issued instruction ใน ncu เป็น **5.77 เทียบกับ 3.58** | V4 ใช้ barrier ในลูป tile และมี shuffle ตอนจบ การรอ barrier จึงเป็นอีกต้นทุนที่พบจาก profiler แต่ยังบอกไม่ได้ว่ากินเวลากี่ ms หรือแยกผลของ shuffle ได้เท่าไร |
| **Occupancy ใกล้เคียงกัน** | ที่ B=16 active warps อยู่ที่ **98.43%** ของเพดานใน V4 และ **99.06%** ใน V3 โดยใช้ **29 เทียบกับ 41 registers/thread** | ตัวเลขรอบนี้ให้หลักฐานน้อยสำหรับคำอธิบายว่า V4 ช้าลงเพราะ occupancy ลดจาก register pressure |

**ข้อจำกัดของการสรุปสาเหตุ** ตัวเลขเวลา **2.13×** มาจาก B=64 แต่โปรไฟล์ที่ใช้ตรวจ mapping มีที่ B=1 และ B=16 เท่านั้น และ V3/V4 เปลี่ยนทั้ง tile size และ thread mapping พร้อมกัน จากหลักฐานที่มี เราจึงอธิบายได้ว่า V4 แลกการคำนวณขนานภายใน warp กับการใช้ข้อมูลซ้ำน้อยลง ส่วนต้นทุนแยกของ barrier และ shuffle ที่ B=64 ยังไม่มีตัวเลขวัด

**วิธีทดสอบสาเหตุต่อ** ใช้ B=64 และ input ชุดเดิม แล้วเปรียบเทียบ V4 ที่เปลี่ยนเฉพาะจำนวน queries ต่อ tile เช่น 4 → 8 โดยคง warp mapping ไว้ ตรวจว่าคะแนนยังตรง และเก็บเวลา, DRAM bytes/score, barrier stalls และ registers ต่อ thread หาก traffic ลดแต่เวลาไม่ลด ให้ตรวจว่าต้นทุน registers หรือ synchronization เพิ่มขึ้นพอจะกลบผลของ reuse หรือไม่ การทดลองนี้เป็นข้อเสนอสำหรับแยกสาเหตุเพิ่มเติม

[สมมติฐาน V4 ในแผนเดิม](OPTIMIZATION_ROADMAP.md#v4--warp-reduction--tiling-combine-สองเทคนิค) · [โค้ด CUDA, raw trials และ ncu metrics](rag-full-20261128T092057661957Z.zip)

## 2. GPU top-k ช่วย retrieval รวมแค่ไหน

| Batch | V4 retrieval (ms) | V5 retrieval (ms) | Paired speedup |
|---:|---:|---:|---:|
| 1 | 2.89 | 2.37 | 1.22× |
| 4 | 4.15 | 2.91 | 1.43× |
| 16 | 16.05 | 10.29 | 1.58× |
| 64 | 54.71 | 34.05 | **1.61×** |

**Hierarchical selection (Week 7).** V5 แบ่งคะแนนเป็น partitions ละ 1,024 ค่า เลือก local top-10 แล้ว merge บน GPU ด้วย block reduction ที่ N=100,000 มี 98 partitions ต่อ query ผล global top-10 ต้องอยู่ใน local top-10 ของ partition ตัวเอง เพราะถ้ามีอย่างน้อย 10 ตัวใน partition เดียวกันอยู่ก่อนหน้า ตัวนั้นย่อมหลุด global top-10 ด้วย วิธีนี้จึงรักษา exact top-k ภายใต้กติกา tie-break เดียวกัน [NVIDIA CUB BlockReduce](https://github.com/NVIDIA/cccl/blob/main/cub/cub/block/block_reduce.cuh)

**Data transfer และ Amdahl’s law (Week 1–2, 8).** ที่ B=64 เวลา selection ลดจาก **16.01 เป็น 0.87 ms** และ D2H ลดจาก **5.60 เป็น 0.02 ms** ส่วน scoring ยังอยู่ราว 33 ms เพราะใช้ kernel เดียวกัน เส้น V4/V5 ในกราฟ scoring จึงเกือบซ้อนกัน ก่อนปรับ selection และ D2H คิดเป็นประมาณ **39.1%** ของ retrieval ต่อ trial ถ้าลดสองส่วนนี้ได้หมดโดยเวลาอื่นคงเดิม จะมีเพดานเร่งประมาณ **1 / (1 − 0.391) = 1.64×** ผลจริง **1.61×** ใกล้เพดานนี้ แม้ปริมาณข้อมูลที่ส่งจะลดลง 5,000 เท่า

ที่ B=64 cuBLAS ทำ scoring **3.39 ms** และ retrieval **26.42 ms** ส่วน V5 ทำ retrieval **34.05 ms** การทดลองเลือก V4 เป็น scorer คงที่เพื่อวัดผลของ GPU top-k โดยตรง จึงยังไม่มีตัวเลขสำหรับการจับคู่ V3 กับ GPU top-k

## การทำซ้ำและข้อจำกัด

1. เปิด [notebook](notebooks/gpu-term-project.ipynb) ใน Colab เลือก **T4 GPU** แล้วกด **Runtime → Run all** ใช้ค่าเริ่มต้นสำหรับรันเต็ม หรือเปิด `QUICK_CHECK` สำหรับชุดเล็ก
2. เปิด [ZIP รอบล่าสุด](rag-full-20261128T092057661957Z.zip) ดู `results/summary.csv`, `results/all_trials.csv`, `results/v4_vs_v5.csv` และ `results/runtime.png` ส่วน `results/profiles/` เก็บ ncu reports กับ metric CSV
3. ใช้ `results/environment.json` และ manifests เทียบรุ่น GPU, workload และ input hashes หากเวลาเปลี่ยนระหว่างรอบให้รายงานทุกรอบที่ใช้อ้างอิง ตัวอย่างคืออันดับ V3/V4 ที่ B=16 เคยสลับกัน ส่วนที่ B=64 V3 เร็วกว่า V4 ทั้งรอบล่าสุดและรอบตรวจซ้ำก่อนหน้า

ผลนี้ใช้ตอบคำถามเรื่อง **ความเร็วและความถูกต้องของ batched exact retrieval** บน corpus ขนาดคงที่และ synthetic embeddings ขอบเขตการวัดจบที่ top-k บน host ส่วนคุณภาพเชิงความหมาย เวลาสร้าง embedding และเวลา LLM อยู่นอกการทดลอง

### ปัญหาที่เจอและวิธีแก้

| ปัญหา | วิธีแก้ |
|---|---|
| Colab ค้างตอนจัดสรร GPU หรือมี sessions เต็ม | ใช้ T4 session ที่เชื่อมไว้และยืนยันชื่อ GPU จาก output ก่อนเริ่มวัด |
| บรรทัดว่างระหว่าง V1 กับ V2 หายไป ทำให้ source hash ไม่ตรง | คืนตัวคั่นตามต้นฉบับตอนประกอบ CUDA source แล้วตรวจ SHA-256 และรันทั้ง notebook ใหม่ |
| คะแนนเท่ากันและข้อมูลท้าย partition กระทบลำดับ top-k | ใช้ document ID เป็น tie-break, ทำเครื่องหมาย padding ว่า invalid และตรวจ IDs กับ scores บนคะแนนชุดเดียวกัน |
| อาจนับเวลา GPU ซ้ำเมื่อนำมาประกอบ breakdown | ใช้ host stages ที่ไม่ซ้อนกันสำหรับสัดส่วน retrieval และรายงาน CUDA-event time แยกสำหรับ kernel |

[แผนการทดลอง V0–V5](OPTIMIZATION_ROADMAP.md) · [Week 5 Memory Hierarchy](../week-5/week5_gpu_memory.pdf) · [Week 7 Reduction](../week-7/Week_7_Reduction_and_Scan.pdf) · [Week 9 Performance Lab](../week-9/lab/send/report.md) · [Week 10 Profiling Lab](../week-10/lab/send/report.md)
