# AD3D residual diffusion

Mỗi vết lõm được biểu diễn bằng trường signed depth trong hệ trục tiếp tuyến của patch. Độ sâu dương là chuyển động vào bề mặt. Mô hình học **r = signed depth − preset depth** trên raster 64×64. Preset điều khiển độ sâu, hai bán kính và góc xoay. Mô hình dự đoán nhiễu của residual dựa trên raster bề mặt đích, preset và K profile nguồn. Khi sinh, DDIM khôi phục residual rồi cộng lại preset, nội suy về các điểm gốc và tạo mask cùng offset.

| Thư mục | Thành phần |
|---|---|
| configs | Tham số grid, số reference, diffusion và train. Có cấu hình smoke |
| data | Manifest, đọc patch và episode sampler chọn reference từ các vật thể khác query |
| geometry | Căn chỉnh cặp điểm tương ứng, chart tiếp tuyến, signed depth, fit preset và biến dạng 3D |
| synthetic | Sinh cặp pretrain từ normal train Anomaly-ShapeNet/Real3D-AD, chia theo vật thể |
| models | Reference-set encoder, U-Net điều biến theo điều kiện, DDPM loss, DDIM sampling và checkpoint |
| baselines | Preset, resample residual nguồn và trung bình có trọng số theo hình học |
| evaluation | Sai số hình thái, coverage, near-copy, export cặp điểm và adapter offset PO3AD |

## Pretrain trên máy lab

Các lệnh giả định bạn đang ở gốc repo với môi trường Python đã có PyTorch CUDA. Dùng đường dẫn đến bộ normal train đã cài.

~~~bash
python -m pip install -e .

python -m ad3d_residual prepare-synthetic \
  --dataset AnomalyShapeNet --data-root /data/PO3AD/datasets/AnomalyShapeNet \
  --categories all --out runs/residual/patches

CUDA_VISIBLE_DEVICES=0 python -m ad3d_residual train \
  --manifest runs/residual/patches/patches.json --out runs/residual/model --device cuda:0

CUDA_VISIBLE_DEVICES=0 python -m ad3d_residual generate \
  --manifest runs/residual/patches/patches.json --out runs/residual/validation \
  --checkpoint runs/residual/model/best.pt --split val --shots 1 --count 32

python -m ad3d_residual evaluate \
  --manifest runs/residual/patches/patches.json \
  --predictions runs/residual/validation/predictions.json --out runs/residual/metrics.json
~~~

Với Real3D-AD, chọn `--dataset Real3D` và đường dẫn tương ứng. Đặt `CUDA_VISIBLE_DEVICES=1` và dùng thư mục run riêng khi chạy hai bộ song song. Cấu hình K=1/3/5 cần tối thiểu 12 hình học normal độc lập trong các class đã chọn để mỗi split có đủ một query và năm reference. Với bốn template, sao chép cấu hình mặc định, đổi `shots` thành `[1]` và truyền cùng file qua `--config` ở các bước. `history.json` ghi thời gian từng epoch để ước lượng thời gian chạy đủ 36 epoch.

Synthetic dùng hình thái được chia sẻ giữa các vật thể trong mỗi nhóm. Val sử dụng các vật thể và nhóm hình thái riêng. Số episode là số lượt lấy mẫu để train. Số cặp được tạo trước chạy theo số vật thể và số nhóm hình thái, mặc định 16 mỗi split. Các số liệu synthetic dùng để kiểm tra quá trình học và kiểm thử giao thức.

## Đối chứng và cặp scan thật

Để đối chiếu, chạy generate với cùng split, --shots, --count, --draws và --seed. Các lựa chọn --method preset, resample, interpolate dùng chung preset, lịch query và tập reference với diffusion. Evaluate ghi MAE trên ROI và vùng quan sát, IoU mask, sai số P95 depth, khoảng cách đến reference gần nhất, tỷ lệ near-copy và coverage theo query. Chỉ dùng reference có overlap ít nhất 50% ROI và 12 pixel để đo near-copy. Coverage là tỷ lệ episode có ít nhất một lần sinh đạt MAE ROI trong ngưỡng cấu hình. Độ sâu được biểu diễn theo bán kính patch.

Để chạy few-shot trên scan đã chuẩn bị, dùng prepare-pairs với JSON manifest schema_version 1 và rows. Mỗi row có id, group_id, category, split, units, morphology và path tới NPZ. Gán reference và test cho vật thể khác nhau cùng morphology. NPZ chứa clean_xyz, site và outward. Thêm input_xyz cùng thứ tự điểm khi có scan sau. Mảng stable gồm các correspondence ổn định dùng căn chỉnh rigid. Reference có thể fit preset từ cặp quan sát. Query test cần khai báo preset trong manifest bằng depth, radius_u, radius_v và yaw do bạn định trước. Train checkpoint từ pretrain được nạp trực tiếp khi generate --split test. Giao thức này nhận patch sạch hoặc cặp scan đã thiết lập tương ứng điểm.

## Detector downstream

Bank của detector cần predictions từ cả hai split. Ví dụ dưới đây dùng 512 lượt sinh từ train và 32 lượt validation đã tạo ở trên.

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m ad3d_residual generate \
  --manifest runs/residual/patches/patches.json --out runs/residual/train-predictions \
  --checkpoint runs/residual/model/best.pt --split train --shots 1 --count 512

python -m ad3d_residual export-bank \
  --predictions runs/residual/train-predictions/predictions.json \
                runs/residual/validation/predictions.json \
  --out runs/residual/bank

python -m ad3d.po3ad_runner train \
  --repo /data/PO3AD --dataset AnomalyShapeNet \
  --data-root /data/PO3AD/datasets/AnomalyShapeNet --category cup0 \
  --bank-manifest runs/residual/bank/detector_bank.json \
  --gpu-id 0 --epochs 1 --batch 2 --data-repeat 2 --workers 0 \
  --out runs/residual/po3ad-cup0-check
~~~

Bank chứa các cặp XYZ cùng thứ tự, mask và offset quan sát trừ sạch. Đặt `--category` theo class có trong split train của bank. Chạy PO3AD trong môi trường có MinkowskiEngine và dùng lệnh ở README gốc để chấm checkpoint trên test gốc. Có thể dùng cùng bank với `python -m ad3d train-detector --manifest runs/residual/bank/detector_bank.json --out runs/residual/point-detector --model point-graph`. So sánh các generator qua bank cùng ngân sách, cùng cách lấy patch và cùng trainer.

## Kiểm tra nhanh

~~~bash
python -m unittest discover -s tests -v
python -m ad3d_residual prepare-synthetic --fixture \
  --config ad3d_residual/configs/smoke.json --out runs/residual-smoke --morphologies 2
~~~

Smoke CPU kiểm tra dữ liệu, baseline, morph metrics, export bank và huấn luyện detector GBDT. Test forward/backward và sampling của diffusion chạy trong môi trường có PyTorch. Bench CUDA và đánh giá dữ liệu thật chạy tại lab.
