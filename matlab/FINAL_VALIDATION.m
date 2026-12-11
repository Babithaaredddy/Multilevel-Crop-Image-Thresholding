% FINAL_VALIDATION.m
% Minimal MATLAB version of our Python pipeline.
% Matches the same steps: Lab conversion -> filter -> cross-entropy threshold -> metrics.

clear; clc;

img = imread('WHEAT.jpg');          % <-- change filename if needed
rgb = im2double(img);

% Step 1: CIE Lab conversion
lab = rgb2lab(rgb);
L = lab(:,:,1) / 100;

% Step 2: Gaussian filter
filtered = imgaussfilt(L, 2);

% Step 3: Simple 2-threshold cross-entropy search (same as our Python trial)
scaled = uint8(filtered * 255);
hist = imhist(scaled);
levels = (0:255)' / 255;
bestCE = Inf; bestT = [0 0];

for t1 = 10:20:245
    for t2 = t1+10:20:245
        bounds = [0 t1 t2 256];
        ce = 0;
        for i = 1:3
            lo = bounds(i)+1; hi = bounds(i+1);
            if hi < lo, continue; end
            h = hist(lo:hi); lv = levels(lo:hi);
            s = sum(h);
            if s <= 0, continue; end
            m = sum(h.*lv)/s;
            if m <= 0, continue; end
            ce = ce + sum(h.*lv.*log(lv./m + 1e-12));
        end
        if ce < bestCE
            bestCE = ce; bestT = [t1 t2];
        end
    end
end

% Step 4: Build segmented image
bounds = [0 bestT 256];
segmented = zeros(size(filtered));
sc = double(scaled);
for i = 1:3
    mask = sc >= bounds(i) & sc < bounds(i+1);
    segmented(mask) = (i-1)/2;
end

% Step 5: Metrics
psnrVal = psnr(segmented, L);
ssimVal = ssim(segmented, L);
rmseVal = sqrt(mean((segmented(:)-L(:)).^2));

% Show results
figure;
subplot(1,4,1); imshow(rgb); title('Original');
subplot(1,4,2); imshow(L); title('Lab - L channel');
subplot(1,4,3); imshow(filtered); title('Filtered');
subplot(1,4,4); imshow(segmented); title('Segmented');

fprintf('Thresholds: %d, %d\n', bestT(1), bestT(2));
fprintf('PSNR: %.4f dB\n', psnrVal);
fprintf('SSIM: %.4f\n', ssimVal);
fprintf('RMSE: %.4f\n', rmseVal);
