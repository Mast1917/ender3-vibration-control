%% Grafik evaluasi akhir dari hasil_akhir/metrik_lengkap.csv (dibuat oleh evaluasi_akhir.py)
clear; clc; close all;
folder = fileparts(mfilename('fullpath'));
if ~isempty(folder), cd(folder); end
T = readtable(fullfile('hasil_akhir', 'metrik_lengkap.csv'), 'TextType', 'string');
semua = ["PID+FF" "ZV" "ZVD" "PID+FF (retuned)" "ZV (retuned)" "ZVD (retuned)" "MPC+KF" "RL+KF"];
warna = [0.45 0.45 0.45; 0 0.62 0.45; 0.55 0.55 0; 0.70 0.70 0.70; 0.45 0.82 0.70; 0.78 0.78 0.40; 0.84 0.37 0; 0 0.45 0.70];
lint  = ["square_nominal" "square_aggressive" "zigzag_aggressive" "circle"];
judul = ["Square, slow" "Square, fast" "Zigzag, fast" "Circle"];
R = groupsummary(T, ["trajectory" "m_scale" "k_scale" "c_scale" "controller"], "mean");   % RL: rata-rata 3 seed

%% Plant nominal: kontur dan getaran sisa
B = zeros(numel(lint), numel(semua));  V = B;
for i = 1:numel(lint)
    for j = 1:numel(semua)
        q = R(R.trajectory == lint(i) & R.controller == semua(j) & R.m_scale == 1 & R.k_scale == 1 & R.c_scale == 1, :);
        B(i, j) = q.mean_contour_max_mm;  V(i, j) = q.mean_resid_vib_mm;
    end
end
kanvas(7, 3);  tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for s = 1:2
    nexttile;  if s == 1, M = B; else, M = V; end
    h = bar(M);  for j = 1:numel(semua), h(j).FaceColor = warna(j, :);  h(j).BaseValue = 1e-3; end
    set(gca, 'YScale', 'log', 'XTickLabel', judul);  ylim([1e-3 5]);  xtickangle(0);  grid on;
    if s == 1, ylabel('Max. contour error (mm)'); else, ylabel('Residual vibration (mm)'); end
end
lg = legend(semua, 'NumColumns', 4);  lg.Layout.Tile = 'south';
simpan(gcf, 'nominal');

%% Peta ketahanan: persegi agresif, redaman nominal
ms = [1.3 1 0.7];  ks = [0.8 1 1.2];
kanvas(7, 3.6);  tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
for j = [1 2 3 7 4 5 6 8]
    M = zeros(3);
    for a = 1:3
        for b = 1:3
            q = R(R.trajectory == "square_aggressive" & R.controller == semua(j) & R.m_scale == ms(a) & R.k_scale == ks(b) & R.c_scale == 1, :);
            M(a, b) = q.mean_contour_max_mm;
        end
    end
    nexttile;  imagesc(M, [0 3]);  axis image;  title(semua(j));  colormap(flipud(gray(64))*0.75 + 0.25*[1 1 1]);
    set(gca, 'XTick', 1:3, 'XTickLabel', {'-20%', '0', '+20%'}, 'YTick', 1:3, 'YTickLabel', {'+30%', '0', '-30%'});
    xlabel('stiffness');  ylabel('mass');
    for a = 1:3
        for b = 1:3
            c = [0 0 0];  if M(a, b) > 1.8, c = [1 1 1]; end
            text(b, a, sprintf('%.2f', M(a, b)), 'HorizontalAlignment', 'center', 'Color', c);
        end
    end
end
simpan(gcf, 'peta_ketahanan');

%% Sebaran pada 9 plant (massa x kekakuan, redaman nominal)
kanvas(7, 3);  tiledlayout(1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
for i = 1:numel(lint)
    nexttile;  hold on;  grid on;  box on;
    for j = 1:numel(semua)
        q = R(R.trajectory == lint(i) & R.controller == semua(j) & R.c_scale == 1, :);
        boxchart(j*ones(height(q), 1), q.mean_contour_max_mm, 'BoxFaceColor', warna(j, :), 'MarkerColor', warna(j, :));
        n = q(q.m_scale == 1 & q.k_scale == 1, :);
        plot(j, n.mean_contour_max_mm, 'kp', 'MarkerFaceColor', 'k', 'MarkerSize', 5);
    end
    set(gca, 'YScale', 'log', 'XTick', 1:numel(semua), 'XTickLabel', semua);  xtickangle(60);  ylim([3e-3 5]);  title(judul(i));
    if i == 1, ylabel('Max. contour error (mm)'); end
end
simpan(gcf, 'sebaran_ketahanan');
fprintf('Grafik tersimpan di hasil_akhir\n');

function kanvas(l, t)
figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 l t]);
end

function simpan(fig, nama)
set(findall(fig, '-property', 'FontSize'), 'FontSize', 8);
exportgraphics(fig, fullfile('hasil_akhir', [nama '.png']), 'Resolution', 300);
exportgraphics(fig, fullfile('hasil_akhir', [nama '.pdf']), 'ContentType', 'vector');
end
