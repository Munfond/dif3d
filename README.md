# AD3D — Train trên Anomaly-ShapeNet và Real3D-AD

Bộ sinh residual diffusion của đề xuất few-shot nằm trong [ad3d_residual](ad3d_residual/README.md). Pipeline đó học phần sai khác signed depth so với preset từ một tập tham chiếu và xuất cặp điểm cho detector.

Bản này dùng dataset đã giải nén trên máy lab. Nó cung cấp point-graph PyTorch hai head mask/offset, baseline GBDT chạy CPU và launcher cho trainer PO3AD gốc. Bộ sinh dùng bề mặt sạch của split train để tạo cặp trước–sau và mask vết lõm.

## 1. Cài đặt

Từ thư mục AD3D_Train, chạy trong môi trường Python 3.10+ của lab đã có PyTorch CUDA.

~~~bash
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
~~~

Nếu cần tạo môi trường CUDA, chọn bản PyTorch tương thích driver máy rồi chạy lệnh cài package ở trên. Point-graph dùng PyTorch 2.3 trở lên. GBDT và bước chuẩn bị dữ liệu dùng NumPy, SciPy, scikit-learn. [PyTorch installation](https://pytorch.org/get-started/locally/).

| Dataset | Ví dụ thư mục đặt trong --data-root | Nguồn mẫu sạch |
|---|---|---|
| AnomalyShapeNet | PO3AD/datasets/AnomalyShapeNet hoặc PO3AD/datasets/AnomalyShapeNet/dataset/pcd | pcd/\<class\>/train. Khi thiếu thư mục đó, đọc obj/\<class\>/*template*.obj |
| Real3D | PO3AD/datasets/Real3D hoặc PO3AD/datasets/Real3D/Real3D-AD-PCD | Real3D-AD-PCD/\<class\>/train. Khi thiếu, đọc Real3D-AD-PLY/\<class\>/*template*.ply |

Có thể truyền thư mục gốc PO3AD. Nếu archive có thêm một lớp thư mục, truyền thẳng thư mục chứa các class. Với bộ Real3D đã cắt cloud, chọn --real3d-train-split train_cut. Dùng --mesh-root nếu mesh nằm ở chỗ khác. [Cấu trúc PO3AD](https://github.com/yjnanan/PO3AD) · [Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet) · [Real3D-AD](https://github.com/M-3LAB/Real3D-AD).

Kiểm tra số normal, test và GT trước khi chạy lâu.

~~~bash
python -m ad3d inspect-benchmark --dataset AnomalyShapeNet \
  --data-root /data/PO3AD/datasets/AnomalyShapeNet --categories cup0 helmet0 jar0

python -m ad3d inspect-benchmark --dataset Real3D \
  --data-root /data/PO3AD/datasets/Real3D --categories all
~~~

## 2. Train và chấm trên hai GPU

Thay /data/PO3AD bằng đường dẫn máy lab. Chạy hai lệnh trong hai terminal. Mỗi chương trình thấy một GPU local cuda:0 sau CUDA_VISIBLE_DEVICES.

### GPU vật lý 0

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m ad3d train-benchmark \
  --dataset AnomalyShapeNet --data-root /data/PO3AD/datasets/AnomalyShapeNet \
  --categories cup0 helmet0 jar0 --generator dent \
  --model point-graph --device cuda:0 \
  --train-patches 2048 --val-patches 256 --patch-points 1536 \
  --points 1024 --batch 8 --epochs 36 --workers 4 --seed 42 \
  --out runs/asn_dent_s42 --eval
~~~

### GPU vật lý 1

~~~bash
CUDA_VISIBLE_DEVICES=1 python -m ad3d train-benchmark \
  --dataset Real3D --data-root /data/PO3AD/datasets/Real3D \
  --categories airplane --generator dent \
  --model point-graph --device cuda:0 \
  --train-patches 2048 --val-patches 256 --patch-points 1536 \
  --points 1024 --batch 8 --epochs 36 --workers 4 --seed 42 \
  --out runs/real_airplane_dent_s42 --eval
~~~

Ở point-graph, số patch chia đều giữa các class được chọn. Mỗi class giữ mẫu sạch cuối theo thứ tự tên làm nguồn validation độc lập. File GT của test được dùng ở bước eval. Mẫu lỗi được chấm trên XYZ và mask cùng thứ tự trong file GT, theo luồng dữ liệu PO3AD. Mẫu sạch được chấm trên cloud gốc.

Generator "dent" dùng profile đầu ép ellipse với độ cao bề mặt trong hệ trục tiếp tuyến. "normal-offset" dùng falloff tham số trên cùng lịch patch. Để so hai nhánh, đổi --generator normal-offset và --out, dùng cùng seed và cùng thông số train. Nhánh sinh theo tham chiếu vật lý trong báo cáo AD3D lấy dữ liệu từ các cặp scan lab và thư viện FEM qua các lệnh train-surrogate, fit và synthesize.

## 3. Kết quả và resume

| File trong --out | Nội dung |
|---|---|
| data/detector_bank.json | Danh sách patch train/val và mẫu sạch tạo ra chúng |
| checkpoints/best.pt | Checkpoint có macro P-AP cao nhất trên synthetic validation |
| checkpoints/last.pt | Model và optimizer/scheduler để resume |
| checkpoints/history.json | Loss, P-AP validation, số bước và thời gian theo epoch |
| data/detector_test.json | Manifest test khi dùng --eval |
| eval/metrics.json | O-AUROC, P-AUROC, AP, AUPR hình thang, prevalence theo class và macro |
| eval/index.json và eval/predictions/ | Điểm object và điểm anomaly theo thứ tự điểm của benchmark |

Resume bằng cách chạy lại đúng lệnh train và thêm --resume runs/asn_dent_s42/checkpoints/last.pt. Để train một lượt độc lập, dùng --out mới. Với 2.048 patch, batch 8 và 36 epoch, có 9.216 bước cập nhật khi bank đủ lịch.

Có thể chấm lại một checkpoint đã train. Chỉ bước chuẩn bị test cần đọc dữ liệu gốc.

~~~bash
python -m ad3d prepare-benchmark --dataset AnomalyShapeNet \
  --data-root /data/PO3AD/datasets/AnomalyShapeNet \
  --categories cup0 helmet0 jar0 --split test --out runs/asn_dent_s42/data

CUDA_VISIBLE_DEVICES=0 python -m ad3d eval-detector \
  --model point-graph --device cuda:0 \
  --test runs/asn_dent_s42/data/detector_test.json \
  --checkpoint runs/asn_dent_s42/checkpoints/best.pt --out runs/asn_dent_s42/eval
~~~

Với CPU smoke trên dataset của lab, dùng --model gbdt --iterations 8 --train-patches 24 --val-patches 8 --patch-points 512 và một --out khác. Lượt này tạo detector.joblib.

## 4. Train với detector PO3AD gốc

Launcher dùng repo yjnanan/PO3AD trong môi trường của repo, gồm PyTorch, CUDA, MinkowskiEngine, Open3D, tensorboardX và các dependency của PO3AD. Chạy lệnh từ thư mục AD3D_Train đã giải nén. Launcher nối dữ liệu qua symlink trong thư mục run. Đầu vào train của upstream dùng các file mesh template OBJ cho Anomaly-ShapeNet và PLY cho Real3D. Truyền --mesh-root nếu thư mục mesh tách khỏi dataset. [Upstream PO3AD](https://github.com/yjnanan/PO3AD).

Kiểm tra một epoch với batch nhỏ. Sau đó chạy cấu hình chính ở thư mục run mới.

~~~bash
python -m ad3d.po3ad_runner train \
  --repo /data/PO3AD --dataset AnomalyShapeNet \
  --data-root /data/PO3AD/datasets/AnomalyShapeNet --category cup0 \
  --gpu-id 0 --generator dent --epochs 1 --batch 2 --data-repeat 2 --workers 0 \
  --out runs/po3ad_cup0_check
~~~

Train theo lịch 1.000 epoch, batch 32, data repeat 100.

~~~bash
python -m ad3d.po3ad_runner train \
  --repo /data/PO3AD --dataset AnomalyShapeNet \
  --data-root /data/PO3AD/datasets/AnomalyShapeNet --category cup0 \
  --gpu-id 0 --generator dent --epochs 1000 --batch 32 --data-repeat 100 --workers 4 \
  --out runs/po3ad_cup0_dent_s42
~~~

Chạy --generator norm-as ở một --out khác để lấy baseline của tác giả. Với Real3D dùng --dataset Real3D, root tương ứng và class như airplane. Với GPU vật lý thứ hai, đặt --gpu-id 1. Trainer upstream lưu checkpoint và log dưới --out/checkpoints.

~~~bash
python -m ad3d.po3ad_runner eval \
  --repo /data/PO3AD --dataset AnomalyShapeNet \
  --data-root /data/PO3AD/datasets/AnomalyShapeNet --category cup0 \
  --gpu-id 0 --checkpoint runs/po3ad_cup0_dent_s42/checkpoints/000001000.pth \
  --out runs/po3ad_cup0_dent_eval
~~~

Dùng đường dẫn checkpoint thực tế nếu đánh giá epoch khác. Để lập bảng paper theo class, so Norm-AS và dent bằng cùng trainer, split, voxel size, seed và lịch train. Point-graph dùng kiến trúc, cách validation và object score riêng.

## 5. Vị trí mã và các phép kiểm đã chạy

| File | Vai trò |
|---|---|
| ad3d/pointio.py và ad3d/benchmark.py | Đọc PCD ASCII, binary, binary_compressed, OBJ/PLY và GT. Tạo bank/manifest |
| ad3d/dents.py | Bộ sinh vết lõm và đối chứng normal-offset |
| ad3d/neural.py | Detector point-graph, loss, checkpoint và inference |
| ad3d/detector.py và ad3d/metrics.py | Baseline CPU và evaluator |
| ad3d/po3ad_runner.py | Gắn generator vào trainer PO3AD thông qua hàm tạo pseudo-anomaly |
| tests/test_benchmark.py | Regression cho hai layout, mask, hai generator, CLI train/eval và tham số launcher |

~~~bash
python -m unittest discover -s tests -v
~~~

Đã chạy train/eval CPU trên fixture theo hai layout. Kiểm tra launcher qua test giả lập lời gọi upstream và đã đối chiếu interface với mã gốc. Đã compile mã point-graph. Forward/backward PyTorch và train PO3AD CUDA cần chạy ở môi trường lab có các dependency tương ứng.
