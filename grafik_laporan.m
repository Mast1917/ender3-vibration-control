%% Grafik laporan: profil gerak referensi dan kurva latihan RL
% Data: hasil_akhir/profil_gerak.csv (trajectories.py) dan models/*_curve.csv (catatan latihan PyTorch)
clear; clc; close all;
folder = fileparts(mfilename('fullpath'));
if ~isempty(folder), cd(folder); end

%% Profil trapezoidal dan S-curve, sumbu X, sisi pertama persegi (0,4 m/s, 10 m/s^2)
T = readtable(fullfile('hasil_akhir', 'profil_gerak.csv'), 'TextType', 'string');
nama = ["trapezoidal" "scurve"];  warna = [0.45 0.45 0.45; 0 0.62 0.45];
kanvas(3.5, 2.6);  tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
for s = 1:2
    nexttile;  hold on;  grid on;  box on;
    for j = 1:2
        q = T(T.profile == nama(j), :);
        if s == 1, y = q.vx; else, y = q.ax; end
        plot(q.t, y, 'Color', warna(j, :), 'LineWidth', 1.3);
    end
    xlim([0 0.4]);
    if s == 1, ylabel('Velocity (m/s)');  ylim([0 0.5]);  legend('Trapezoidal', 'S-curve', 'Location', 'south');
    else, ylabel('Acceleration (m/s^2)');  xlabel('Time (s)');  ylim([-12 12]); end
end
simpan(gcf, 'profil_gerak');

%% Kurva latihan: RMSE validasi, rata-rata dan rentang 3 seed
varian = ["kf-dr" "kf-nodr" "enc-dr"];  label = ["KF, DR" "KF, no DR" "Encoder, DR"];
warna = [0 0.45 0.70; 0.35 0.70 0.90; 0.80 0.47 0.65];
kanvas(3.5, 2.3);  tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for ax = ["X" "Y"]
    nexttile;  hold on;  grid on;  box on;  g = gobjects(1, 3);
    for j = 1:3
        V = [];
        for s = 0:2
            C = readmatrix(fullfile('models', sprintf('ppo_%s_%s_s%d_curve.csv', ax, varian(j), s)));
            V(:, s + 1) = C(:, 2); %#ok<SAGROW>
        end
        x = C(:, 1)/1e6;
        fill([x; flipud(x)], [min(V, [], 2); flipud(max(V, [], 2))], warna(j, :), 'FaceAlpha', 0.2, 'EdgeColor', 'none');
        g(j) = plot(x, mean(V, 2), 'Color', warna(j, :), 'LineWidth', 1.3);
    end
    set(gca, 'YScale', 'log');  title('Axis ' + ax);  xlabel('Policy steps (million)');  xlim([0 1.5]);
    if ax == "X", ylabel('Validation RMSE (mm)'); end
end
lg = legend(g, label, 'NumColumns', 3);  lg.ItemTokenSize = [14 8];  lg.Layout.Tile = 'south';
simpan(gcf, 'kurva_latihan');
fprintf('Grafik laporan tersimpan di hasil_matlab\n');

function kanvas(l, t)
figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 l t]);
end

function simpan(fig, nama)
set(findall(fig, '-property', 'FontSize'), 'FontSize', 8);
exportgraphics(fig, fullfile('hasil_matlab', [nama '.png']), 'Resolution', 300);
exportgraphics(fig, fullfile('hasil_matlab', [nama '.pdf']), 'ContentType', 'vector');
end
