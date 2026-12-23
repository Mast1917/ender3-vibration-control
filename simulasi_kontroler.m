%% Simulasi kontroler robot Cartesian bersabuk (Creality Ender-3 V2)
% Isi  : respons frekuensi sumbu sabuk, lalu lintasan persegi 100 mm (400 mm/s, 10 m/s^2)
%        dengan PID+FF, ZV, MPC+KF, dan RL+KF pada plant yang sama, kestabilan MPC,
%        pengaruh kekakuan sabuk, dan perbandingan dengan PID yang disetel ulang.
% Butuh: policy_rl.mat (bobot jaringan hasil training PPO). Tidak perlu toolbox.
% Hasil: folder hasil_matlab (grafik PNG dan tabel CSV).
clear; clc; close all;
folder = fileparts(mfilename('fullpath'));
if ~isempty(folder), cd(folder); end
if ~exist('hasil_matlab', 'dir'), mkdir('hasil_matlab'); end

%% KONFIGURASI
P.dt    = 1e-3;                     % [s]     periode kontrol
P.sub   = 5;                        % langkah integrasi 0,2 ms
P.m_m   = [0.13 0.13];              % [kg]    massa ekuivalen motor X, Y
P.m_n   = [0.40 0.85];              % [kg]    carriage (X), meja (Y)
P.k     = [8000 8000];              % [N/m]   kekakuan sabuk
P.c     = [2.8 2.8];                % [N s/m] redaman sabuk
P.b     = [0.5 0.5];                % [N s/m] gesekan motor
P.u_max = 60;                       % [N]     gaya maksimum
P.enc   = 0.040/3200;               % [m]     resolusi encoder
P.Kp = [1800 2200];  P.Ki = [50 50];  P.Kd = [45 55];   % gain PID asli
P.Kp2 = [7800 4500];  P.Kd2 = [140 140];           % disetel ulang untuk Ender-3 V2 (penyetelan_pid.py)
P.net = load('policy_rl.mat');

%% RESPONS FREKUENSI
f = logspace(0, 2.3, 1500);  s = 1i*2*pi*f;
kanvas(7, 4.2);
for ax = 1:2
    mm = P.m_m(ax); mn = P.m_n(ax); k = P.k(ax); c = P.c(ax); b = P.b(ax);
    zs = c*s + k;
    den = (mm*s.^2 + (b + c)*s + k).*(mn*s.^2 + zs) - zs.^2;
    Gm = (mn*s.^2 + zs)./den;       % gaya motor -> posisi motor
    Gn = zs./den;                   % gaya motor -> posisi nozzle
    mu = mm*mn/(mm + mn);
    fprintf('Sumbu %s: motor bebas %.1f Hz, motor ditahan %.1f Hz, zeta = %.3f\n', ...
        char('W' + ax), sqrt(k/mu)/(2*pi), sqrt(k/mn)/(2*pi), c/(2*sqrt(k*mu)));
    subplot(2, 2, ax);
    semilogx(f, 20*log10(abs(Gm)), f, 20*log10(abs(Gn)), 'LineWidth', 1.3); grid on;
    title(['Axis ' char('W' + ax)]); ylabel('Magnitude (dB, m/N)'); xlim([1 200]);
    legend('motor x_m', 'nozzle x_n', 'Location', 'southwest');
    subplot(2, 2, ax + 2);
    semilogx(f, unwrap(angle(Gm))*180/pi, f, unwrap(angle(Gn))*180/pi, 'LineWidth', 1.3); grid on;
    xlabel('Frequency (Hz)'); ylabel('Phase (deg)'); xlim([1 200]);
end
simpan(gcf, 'respons_frekuensi');

%% SIMULASI LINTASAN PERSEGI
titik = [0 0; 0.1 0; 0.1 0.1; 0 0.1; 0 0];
ref   = lintasan(titik, 0.40, 10, P.dt);
nama  = {'PID+FF', 'ZV', 'MPC+KF', 'RL+KF'};
kasus = {'Nominal', [1 1]; 'Mass +30%, k -20%', [1.3 0.8]; 'Mass -30%, k +20%', [0.7 1.2]};
hasil = cell(size(kasus, 1), numel(nama));  tabel = {};
for i = 1:size(kasus, 1)
    for j = 1:numel(nama)
        h = simulasi(nama{j}, ref, kasus{i, 2}, P);
        h.kontur = kontur(h.nozzle, titik)*1e3;
        ekor = h.nozzle(h.n_cmd + 51:end, :)*1e3;
        h.getar = max(max(ekor) - min(ekor))/2;
        hasil{i, j} = h;
        tabel(end + 1, :) = {kasus{i, 1}, nama{j}, max(h.kontur), sqrt(mean(h.kontur.^2)), h.getar, max(abs(h.u(:)))}; %#ok<SAGROW>
    end
end
tabel = cell2table(tabel, 'VariableNames', {'Plant', 'Controller', 'ContourMax_mm', 'ContourRMS_mm', 'ResidualVib_mm', 'ForceMax_N'});
disp(tabel);
writetable(tabel, fullfile('hasil_matlab', 'tabel_matlab.csv'));

%% GRAFIK
warna = [0.45 0.45 0.45; 0 0.62 0.45; 0.84 0.37 0; 0 0.45 0.70];   % PID, ZV, MPC, RL
kanvas(3.5, 2.9);  tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for i = 1:2
    nexttile; hold on; grid on; box on;
    plot(titik(:, 1)*1e3, titik(:, 2)*1e3, 'k-', 'LineWidth', 0.8);
    for j = 1:numel(nama)
        plot(hasil{i, j}.nozzle(:, 1)*1e3, hasil{i, j}.nozzle(:, 2)*1e3, 'Color', warna(j, :), 'LineWidth', 1.2);
    end
    xlim([98.5 102]); ylim([-0.5 6]); xlabel('X (mm)'); ylabel('Y (mm)'); title(kasus{i, 1});
end
lg = legend(['Reference', nama], 'NumColumns', 3);  lg.Layout.Tile = 'south';
simpan(gcf, 'sudut');

kanvas(7, 2.8);
for i = 1:2
    subplot(1, 2, i); hold on; grid on; box on;
    for j = 1:numel(nama)
        e = hasil{i, j}.kontur;
        plot((0:numel(e) - 1)*P.dt, e, 'Color', warna(j, :), 'LineWidth', 1.2);
    end
    xlabel('Time (s)'); ylabel('Contour error (mm)'); title(kasus{i, 1});
    if i == 1, legend(nama, 'Location', 'northwest'); end
end
simpan(gcf, 'galat_kontur');

kanvas(3.5, 3.6);
for j = [4 3 1]
    h = hasil{1, j};
    subplot(2, 1, 1); hold on; grid on; box on;
    plot((0:size(h.u, 1) - 1)*P.dt, h.u(:, 1), 'Color', warna(j, :), 'LineWidth', 1);
    subplot(2, 1, 2); hold on; grid on; box on;
    plot((0:size(h.u, 1) - 1)*P.dt, (h.ref(:, 1) - h.nozzle(:, 1))*1e3, 'Color', warna(j, :), 'LineWidth', 1);
end
subplot(2, 1, 1); ylabel('Motor force X (N)'); legend(nama([4 3 1]), 'Location', 'northeast'); title('X axis, nominal plant');
subplot(2, 1, 2); ylabel('Nozzle error X (mm)'); xlabel('Time (s)');
simpan(gcf, 'gaya_dan_galat');

kanvas(3.5, 2.6);
M = reshape(tabel.ContourMax_mm, numel(nama), [])';
bh = bar(M); for j = 1:numel(nama), bh(j).FaceColor = warna(j, :); end
grid on; hold on; yl = xlim; plot(yl, [0.4 0.4], 'k--');
set(gca, 'XTickLabel', kasus(:, 1)); ylabel('Max. contour error (mm)');
legend([nama, {'Nozzle diameter'}], 'Location', 'northeast');  ylim([0 3.6]);
simpan(gcf, 'ringkasan_kontur');
%% KESTABILAN MPC DAN SWEEP KEKAKUAN SABUK
% Model di dalam kontroler tetap 8000 N/m, yang diubah hanya kekakuan plant.
ks = [5 6 7 8 9 10 11 12 13 14 16 18 20 25 30 38.5]*1e3;
kr = linspace(4e3, 40e3, 181);  rho = zeros(numel(kr), 2);
for ax = 1:2
    m = siapkan_mpc(ax, P);
    for i = 1:numel(kr), rho(i, ax) = radius_mpc(ax, kr(i), m, P); end
    fprintf('Sumbu %s: radius spektral MPC nominal %.4f, tidak stabil mulai k = %.0f N/m\n', ...
        char('W' + ax), radius_mpc(ax, P.k(ax), m, P), fzero(@(k) radius_mpc(ax, k, m, P) - 1, [9e3 30e3]));
end
sweep = zeros(numel(ks), numel(nama));
for i = 1:numel(ks)
    for j = 1:numel(nama)
        h = simulasi(nama{j}, ref, [1 ks(i)/8000], P);
        sweep(i, j) = max(kontur(h.nozzle, titik))*1e3;
    end
end
sweep = array2table([ks'/1e3 sweep], 'VariableNames', {'k_kN_per_m', 'PID_FF', 'ZV', 'MPC_KF', 'RL_KF'});
disp(sweep);
writetable(sweep, fullfile('hasil_matlab', 'sweep_kekakuan.csv'));

kanvas(3.5, 4.2);  tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile;
for j = 1:numel(nama)
    semilogy(ks/1e3, sweep{:, j + 1}, 'o-', 'Color', warna(j, :), 'LineWidth', 1.2, 'MarkerSize', 3); hold on;
end
grid on; xlim([4 40]); ylim([0.05 30]); plot([8 8], ylim, 'k--');
ylabel('Max. contour error (mm)');
legend([nama, {'Model value'}], 'Location', 'northoutside', 'NumColumns', 3);
nexttile;
plot(kr/1e3, rho, 'LineWidth', 1.3); hold on; grid on; xlim([4 40]); plot(xlim, [1 1], 'k--');
xlabel('True belt stiffness (kN/m)'); ylabel('MPC spectral radius');
legend('Axis X', 'Axis Y', 'Stability limit', 'Location', 'northwest');
simpan(gcf, 'kekakuan');

%% PERBANDINGAN DENGAN PID DAN SHAPER YANG DISETEL ULANG
semua = {'PID+FF', 'ZV', 'ZVD', 'PID+FF (retuned)', 'ZV (retuned)', 'ZVD (retuned)', 'MPC+KF', 'RL+KF'};
G = zeros(numel(semua), 2);  V = G;
for i = 1:2
    for j = 1:numel(semua)
        h = simulasi(semua{j}, ref, kasus{i, 2}, P);
        G(j, i) = max(kontur(h.nozzle, titik))*1e3;
        ekor = h.nozzle(h.n_cmd + 51:end, :)*1e3;  V(j, i) = max(max(ekor) - min(ekor))/2;
    end
end
adil = table(semua', G(:, 1), G(:, 2), V(:, 1), V(:, 2), 'VariableNames', ...
    {'Controller', 'ContourMax_nominal', 'ContourMax_m130_k80', 'ResidualVib_nominal', 'ResidualVib_m130_k80'});
disp(adil);  writetable(adil, fullfile('hasil_matlab', 'setelan_ulang.csv'));
kanvas(7, 2.8);  bh = barh(G);
bh(1).FaceColor = [0.35 0.55 0.75];  bh(2).FaceColor = [0.80 0.40 0.25];
set(gca, 'YTickLabel', semua, 'YDir', 'reverse');  grid on;  xlabel('Max. contour error (mm)');  xlim([0 3.4]);
for i = 1:2
    text(bh(i).YEndPoints + 0.03, bh(i).XEndPoints, compose('%.2f', G(:, i)), 'VerticalAlignment', 'middle');
end
legend('Nominal plant', 'Mass +30%, k -20%', 'Location', 'southeast');
simpan(gcf, 'setelan_ulang');
fprintf('Grafik dan tabel tersimpan di folder hasil_matlab\n');

%% FUNGSI
function r = lintasan(titik, v_max, a_max, dt)
% Profil trapezoidal, berhenti di setiap sudut (sama dengan trajectories.py)
r.p = []; r.v = []; r.a = [];
for i = 2:size(titik, 1)
    d = titik(i, :) - titik(i - 1, :);  L = norm(d);  arah = d/L;
    ta = v_max/a_max;
    if a_max*ta^2 > L, ta = sqrt(L/a_max); tf = 0; else, tf = (L - a_max*ta^2)/v_max; end
    T = 2*ta + tf;  n = ceil((T + dt)/dt - 1e-9);  t = (0:n - 1)'*dt;
    a = a_max*(t < ta) - a_max*(t >= ta + tf & t <= T);
    v = cumsum(a)*dt;  v(end) = 0;  s = cumsum(v)*dt;
    skala = L/s(end);  a = a*skala;  v = v*skala;  s = s*skala;
    m = 1 + (i > 2);
    r.p = [r.p; titik(i - 1, :) + s(m:end)*arah];
    r.v = [r.v; v(m:end)*arah];  r.a = [r.a; a(m:end)*arah];
end
r.a(end, :) = 0;                    % robot sudah berhenti di sampel terakhir
end

function r = shaper(ref, P, jenis, ulang)
% ZV atau ZVD. Frekuensi: motor ditahan (asli) atau mode loop tertutup PID (ulang = true)
for ax = 1:2
    wn = sqrt(P.k(ax)/P.m_n(ax));  z = P.c(ax)/(2*sqrt(P.k(ax)*P.m_n(ax)));
    if ulang, [wn, z] = mode_loop(ax, P); end
    K = exp(-z*pi/sqrt(1 - z^2));  T = pi/(wn*sqrt(1 - z^2))/P.dt;
    if strcmp(jenis, 'ZV'), A{ax} = [1 K]/(1 + K);  d{ax} = round([0 T]); %#ok<AGROW>
    else, A{ax} = [1 2*K K^2]/(1 + K)^2;  d{ax} = round([0 T 2*T]); end %#ok<AGROW>
end
n = size(ref.p, 1);  N = n + max([d{:}]);
for q = 'pva'
    x = ref.(q);  y = zeros(N, 2);
    for ax = 1:2
        for i = 1:numel(A{ax})
            y(:, ax) = y(:, ax) + A{ax}(i)*x(min(max((1:N)' - d{ax}(i), 1), n), ax);
        end
    end
    r.(q) = y;
end
end

function [wn, z] = mode_loop(ax, P)
% Mode terlambat dari loop PID (gain baru) + sabuk nominal, diskret 1 ms
% State: xm vm xn vn, integral, kecepatan terfilter, encoder sebelumnya
S = zeros(7);
for i = 1:7
    q = zeros(7, 1);  q(i) = 1;
    vf = q(6) + 0.4*((q(1) - q(7))/P.dt - q(6));  itg = q(5) - q(1)*P.dt;
    u = -P.Kp2(ax)*q(1) + P.Ki(ax)*itg - P.Kd2(ax)*vf;
    S(:, i) = [plant(q(1:4), u, P.m_m(ax), P.m_n(ax), P.k(ax), P.c(ax), P.b(ax), P); itg; vf; q(1)];
end
L = log(eig(S))/P.dt;  L = L(imag(L) > 1);  [wn, i] = min(abs(L));  z = -real(L(i))/wn;
end

function [Ad, Bd, Ed] = model_diskret(ax, P)
mm = P.m_m(ax); mn = P.m_n(ax); k = P.k(ax); c = P.c(ax); b = P.b(ax);
A = [0 1 0 0; -k/mm -(b + c)/mm k/mm c/mm; 0 0 0 1; k/mn c/mn -k/mn -c/mn];
B = [0 0; 1/mm 0; 0 0; 0 1/mn];     % kolom 1: gaya motor, kolom 2: gaya di nozzle
M = expm([A B; zeros(2, 6)]*P.dt);
Ad = M(1:4, 1:4);  Bd = M(1:4, 5);  Ed = M(1:4, 6);
end

function X = riccati(A, B, Q, R)
% Persamaan Riccati diskret, algoritma doubling
G = B/R*B';  H = Q;  I = eye(size(A));
for i = 1:60
    W = I + G*H;  V = W\A;
    dH = A'*H*V;  G = G + A/W*G*A';  H = H + dH;  A = A*V;
    if norm(dH, 1) < 1e-13*norm(H, 1), break; end
end
X = (H + H')/2;
end

function m = siapkan_mpc(ax, P)
% MPC linear terkondensasi + Kalman filter dengan state gangguan gaya
[A, B, E] = model_diskret(ax, P);
N = 40;  w = [1/50e-6^2, 1/5e-3^2, 1/6.3e-3^2, 1/0.8^2, 1/0.25^2];   % posisi, kecepatan, osilasi, u, du
e = [0 1 0 -1];
Q = diag([0 0 w(1) w(2)]) + w(3)*(e'*e);
Pf = riccati(A, B, Q, w(4) + w(5));
Phi = zeros(4*N, 4);  Gam = zeros(4*N, N);  resp = zeros(4*N, 1);  Ai = eye(4);
for i = 1:N
    resp(4*i - 3:4*i) = Ai*B;  Ai = A*Ai;  Phi(4*i - 3:4*i, :) = Ai;
end
for j = 1:N, Gam(4*j - 3:end, j) = resp(1:4*(N - j + 1)); end
Qb = kron(eye(N), Q);  Qb(end - 3:end, end - 3:end) = Pf;
D = eye(N) - diag(ones(N - 1, 1), -1);
H = Gam'*Qb*Gam + w(4)*eye(N) + w(5)*(D'*D);
m.H = (H + H')/2;  m.GQ = Gam'*Qb;  m.Phi = Phi;  m.gd = sum(Gam, 2);  m.w = w;  m.N = N;
m.m = P.m_m(ax) + P.m_n(ax);  m.b = P.b(ax);  m.defl = P.m_n(ax)/P.k(ax);
m.A = [A B; 0 0 0 0 1];  m.B = [B; 0];  C = [1 0 0 0 0];
Qk = 0.09^2*(m.B*m.B') + 1e-14*eye(5) + 11^2*([E; 0]*[E; 0]');  Qk(5, 5) = 0.14^2;
R = P.enc^2/12;  X = riccati(m.A', C', Qk, R);
m.K = X*C'/(C*X*C' + R);
end

function rho = radius_mpc(ax, k, m, P)
% Radius spektral loop tertutup MPC + Kalman filter saat batas gaya tidak aktif.
% State: plant (4), estimator (5), gaya sebelumnya (1). Referensi nol.
S = zeros(10);
for i = 1:10
    z = zeros(10, 1);  z(i) = 1;  x = z(1:4);  xh = z(5:9);
    xf = xh + m.K*(x(1) - xh(1));
    f = m.GQ*(m.Phi*xf(1:4) + m.gd*xf(5)) + m.w(4)*xf(5);
    f(1) = f(1) - m.w(5)*z(10);
    U = -m.H\f;
    x = plant(x, U(1), P.m_m(ax), P.m_n(ax), k, P.c(ax), P.b(ax), P);
    S(:, i) = [x; m.A*xf + m.B*U(1); U(1)];
end
rho = max(abs(eig(S)));
end

function x = plant(x, u, mm, mn, k, c, b, P)
% Plant dua massa selama 1 ms, langkah integrasi 0,2 ms
hs = P.dt/P.sub;
for i = 1:P.sub
    fb = k*(x(1) - x(3)) + c*(x(2) - x(4));
    x(2) = x(2) + hs*(u - b*x(2) - fb)/mm;  x(4) = x(4) + hs*fb/mn;
    x(1) = x(1) + hs*x(2);  x(3) = x(3) + hs*x(4);
end
end

function h = simulasi(nama, ref, skala, P)
cmd = ref;
ulang = contains(nama, 'retuned');
if startsWith(nama, 'ZV'), cmd = shaper(ref, P, strtok(nama), ulang); end
if ulang, P.Kp = P.Kp2; P.Kd = P.Kd2; end
n = size(cmd.p, 1);  N = n + 300;   % 0,3 s diam di akhir
h.n_cmd = n;  h.nozzle = zeros(N, 2);  h.u = zeros(N, 2);
idx = @(t) min(t, n);
h.ref = ref.p(min((1:N)' + 1, size(ref.p, 1)), :);
for ax = 1:2
    p = cmd.p(:, ax);  v = [cmd.v(:, ax); 0];  a = [cmd.a(:, ax); 0];
    v(n) = 0;  a(n) = 0;
    mm = P.m_m(ax); m0 = P.m_n(ax); b = P.b(ax); c = P.c(ax);
    mn = m0*skala(1);  k = P.k(ax)*skala(2);          % plant asli, bisa berbeda dari model
    x = [p(1); 0; p(1); 0];  integ = 0;  vf = 0;  y_lama = round(x(1)/P.enc)*P.enc;  du = 0;  u_lama = 0;
    if strcmp(nama, 'MPC+KF')
        m = siapkan_mpc(ax, P);  xh = [y_lama; 0; y_lama; 0; 0];
    elseif strcmp(nama, 'RL+KF')
        [Ad, Bd] = model_diskret(ax, P);
        Qk = diag([1e-14, (3/mm*P.dt)^2, 1e-14, (3/m0*P.dt)^2]);  R = P.enc^2/12;  C = [1 0 0 0];
        X = riccati(Ad', C', Qk, R);  L = X*C'/(C*X*C' + R);  xh = x;
        net = @(z) tanh_net(z, P.net, char('W' + ax));
    end
    for t = 1:N
        y = round(x(1)/P.enc)*P.enc;                  % hanya encoder motor yang dibaca
        if strcmp(nama, 'MPC+KF')
            xf = xh + m.K*(y - xh(1));
            j = min(t + (1:m.N)', n);  pj = p(j);  vj = v(j);  aj = a(j);
            Xr = reshape([pj + m.defl*aj, vj, pj, vj]', [], 1);
            uff = m.m*aj + m.b*vj - xf(5);
            f = m.GQ*(m.Phi*xf(1:4) + m.gd*xf(5) - Xr) - m.w(4)*uff;
            f(1) = f(1) - m.w(5)*u_lama;
            U = -m.H\f;  u = min(max(U(1), -P.u_max), P.u_max);   % batas gaya: saturasi
            xh = m.A*xf + m.B*u;  u_lama = u;
        else
            if strcmp(nama, 'RL+KF')
                xf = xh + L*(y - xh(1));
                if mod(t - 1, 2) == 0                 % policy bekerja tiap 2 ms
                    g = [(p(idx(t)) - xf(1))*2e3; (v(idx(t)) - xf(2))*10; (p(idx(t)) - xf(3))*2e3; (v(idx(t)) - xf(4))*10; du/15];
                    for d = [-6 0 3 6 10 15 20 30]
                        q = t + d;
                        if q >= 1, g = [g; 3*v(idx(q)); 0.1*a(idx(q))]; else, g = [g; 0; 0]; end %#ok<AGROW>
                    end
                    du = 15*min(max(net(min(max(g, -10), 10)), -1), 1);
                end
            end
            vf = vf + 0.4*((y - y_lama)/P.dt - vf);  y_lama = y;
            e = p(idx(t)) - y;  integ = integ + e*P.dt;
            u = P.Kp(ax)*e + P.Ki(ax)*integ + P.Kd(ax)*(v(idx(t)) - vf) + (mm + m0)*a(idx(t)) + b*v(idx(t)) + du;
            u = min(max(u, -P.u_max), P.u_max);
            if strcmp(nama, 'RL+KF'), xh = Ad*xf + Bd*u; end
        end
        x = plant(x, u, mm, mn, k, c, b, P);
        h.nozzle(t, ax) = x(3);  h.u(t, ax) = u;
    end
end
end

function a = tanh_net(z, w, s)
a = w.(['W3_' s])*tanh(w.(['W2_' s])*tanh(w.(['W1_' s])*z + w.(['b1_' s])) + w.(['b2_' s])) + w.(['b3_' s]);
end

function e = kontur(q, titik)
% Jarak terdekat setiap posisi nozzle ke lintasan
e = inf(size(q, 1), 1);
for i = 2:size(titik, 1)
    a = titik(i - 1, :);  d = titik(i, :) - a;
    s = min(max((q - a)*d'/(d*d'), 0), 1);
    e = min(e, sqrt(sum((a + s*d - q).^2, 2)));
end
end

function kanvas(l, t)
% Jendela gambar dengan ukuran sesuai kolom IEEE (inci)
figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 l t]);
end

function simpan(fig, nama)
set(findall(fig, '-property', 'FontSize'), 'FontSize', 8);
exportgraphics(fig, fullfile('hasil_matlab', [nama '.png']), 'Resolution', 300);
exportgraphics(fig, fullfile('hasil_matlab', [nama '.pdf']), 'ContentType', 'vector');
end
