1. KHÔNG clean toàn bộ ngay 😄

Đừng:

prompt AI clean 82k rows instantly

vì AI chưa hiểu:

pattern dữ liệu
business logic nhà đất VN.
2. INSPECT DATA TRƯỚC 😄
Làm:
df.head()
df.info()
df.sample(100)

Mục tiêu:

hiểu structure
hiểu địa chỉ viết kiểu gì
hiểu feature business
3. TÌM PATTERN 😄

Ví dụ:

Đường ..., Phường ..., Quận ...
Ngõ ..., Đường ...

=> phát hiện:

pattern địa chỉ
format giá
format diện tích
4. DEFINE BUSINESS RULES 😄
MUST KEEP
số nhà
ngõ
tên đường
phường/xã
quận/huyện

Vì:

location = feature quan trọng nhất
5. KHÔNG delete aggressive 😄
XÓA ONLY IF:
location hierarchy null
row vô nghĩa business
6. TEST CLEANING TRÊN SAMPLE 😄

Ví dụ:

500 rows

trước.

7. VALIDATE 😄

Kiểm tra:

parse đúng chưa?
mất dữ liệu không?
district còn đúng không?
8. LÚC NÀY MỚI SCALE 😄
clean full 82k rows
MINDSET QUAN TRỌNG NHẤT 😄
KHÔNG phải:
AI tự hiểu business
Mà là:
Human define business logic
AI implement at scale