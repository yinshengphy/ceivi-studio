import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ChevronLeft,
  HardDrive,
  KeyRound,
  Loader2,
  LogOut,
  Shield,
  Trash2,
  UserCheck,
  UserPlus,
  Users,
  UserX,
} from 'lucide-react';
import { accountClient, type AccountUser } from '../../api/accountClient';
import { platform } from '../../platform';
import { useAuthStore } from '../../store/useAuthStore';
import { useEditorStore } from '../../store/useEditorStore';
import { BottomSheet } from '../../ui';

function formatStorage(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatDateTime(iso: string | null): string {
  if (!iso) return '从未登录';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return '—';
  const d = new Date(ts);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${y}-${m}-${day} ${hh}:${mm}`;
}

export const SettingsScreen: React.FC = () => {
  const user = useAuthStore((s) => s.user);
  const logout = useAuthStore((s) => s.logout);
  const refreshMe = useAuthStore((s) => s.refreshMe);

  const goProjectsHome = useEditorStore((s) => s.goProjectsHome);
  const addToast = useEditorStore((s) => s.addToast);

  const isAdmin = user?.role === 'admin';

  // Self password form
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [changingOwnPwd, setChangingOwnPwd] = useState(false);

  // Admin user management state
  const [users, setUsers] = useState<AccountUser[]>([]);
  const [loadingUsers, setLoadingUsers] = useState(false);
  const [createOpen, setCreateOpen] = useState(false);
  const [newUsername, setNewUsername] = useState('');
  const [newDisplayName, setNewDisplayName] = useState('');
  const [newUserPassword, setNewUserPassword] = useState('');
  const [newUserRole, setNewUserRole] = useState<'user' | 'admin'>('user');
  const [newUserQuotaMb, setNewUserQuotaMb] = useState('2048');
  const [creatingUser, setCreatingUser] = useState(false);

  const [resetTarget, setResetTarget] = useState<AccountUser | null>(null);
  const [resetPasswordVal, setResetPasswordVal] = useState('');
  const [resettingPwd, setResettingPwd] = useState(false);

  const [deleteTarget, setDeleteTarget] = useState<AccountUser | null>(null);
  const [deletingUser, setDeletingUser] = useState(false);

  const loadUsers = useCallback(async () => {
    if (!isAdmin) return;
    setLoadingUsers(true);
    try {
      const list = await accountClient.adminListUsers();
      setUsers(list);
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : '加载用户列表失败');
    } finally {
      setLoadingUsers(false);
    }
  }, [isAdmin, addToast]);

  useEffect(() => {
    void refreshMe();
    if (isAdmin) {
      void loadUsers();
    }
  }, [isAdmin, loadUsers, refreshMe]);

  const handleChangeOwnPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!currentPassword || !newPassword) {
      addToast('warning', '请填写原密码和新密码');
      return;
    }
    if (newPassword.length < 8) {
      addToast('warning', '新密码长度至少为 8 位');
      return;
    }
    if (newPassword !== confirmPassword) {
      addToast('warning', '两次输入的新密码不一致');
      return;
    }
    setChangingOwnPwd(true);
    try {
      await accountClient.changeOwnPassword(currentPassword, newPassword);
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
      await refreshMe();
      platform.haptic('success');
      addToast('success', '密码修改成功，其他设备的会话已自动失效');
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : '修改密码失败');
    } finally {
      setChangingOwnPwd(false);
    }
  };

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newUsername.trim() || !newUserPassword) return;
    if (newUserPassword.length < 8) {
      addToast('warning', '初始密码至少 8 位');
      return;
    }
    const quotaNum = Math.max(64, Math.min(102400, Number.parseInt(newUserQuotaMb, 10) || 2048));
    setCreatingUser(true);
    try {
      const created = await accountClient.adminCreateUser({
        username: newUsername.trim().toLowerCase(),
        password: newUserPassword,
        displayName: newDisplayName.trim() || undefined,
        role: newUserRole,
        storageQuotaMb: quotaNum,
      });
      setUsers((prev) => [...prev, created]);
      setCreateOpen(false);
      setNewUsername('');
      setNewDisplayName('');
      setNewUserPassword('');
      setNewUserRole('user');
      setNewUserQuotaMb('2048');
      platform.haptic('success');
      addToast('success', `已创建账号 ${created.username}`);
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : '创建账号失败');
    } finally {
      setCreatingUser(false);
    }
  };

  const handleToggleActive = async (target: AccountUser) => {
    try {
      const updated = await accountClient.adminUpdateUser(target.id, {
        isActive: !target.isActive,
      });
      setUsers((prev) => prev.map((u) => (u.id === target.id ? updated : u)));
      addToast('info', updated.isActive ? `已启用账号 ${target.username}` : `已停用账号 ${target.username}`);
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : '更新账号状态失败');
    }
  };

  const handleResetUserPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!resetTarget) return;
    if (resetPasswordVal.length < 8) {
      addToast('warning', '新密码长度至少为 8 位');
      return;
    }
    setResettingPwd(true);
    try {
      await accountClient.adminResetPassword(resetTarget.id, resetPasswordVal);
      addToast('success', `已重置 ${resetTarget.username} 的密码，原登录状态已失效`);
      setResetTarget(null);
      setResetPasswordVal('');
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : '重置密码失败');
    } finally {
      setResettingPwd(false);
    }
  };

  const handleConfirmDeleteUser = async () => {
    if (!deleteTarget || deletingUser) return;
    setDeletingUser(true);
    try {
      await accountClient.adminDeleteUser(deleteTarget.id);
      setUsers((prev) => prev.filter((u) => u.id !== deleteTarget.id));
      addToast('info', `已永久删除账号 ${deleteTarget.username} 及其全部数据`);
      setDeleteTarget(null);
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : '删除账号失败');
    } finally {
      setDeletingUser(false);
    }
  };

  const usedPct =
    user && user.storageQuotaBytes > 0
      ? Math.min(100, Math.round((user.usedBytes / user.storageQuotaBytes) * 100))
      : 0;

  return (
    <div
      data-testid="settings-screen"
      className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col overflow-hidden"
    >
      {/* Top Bar */}
      <header className="w-full shrink-0 pt-[env(safe-area-inset-top)] bg-[#0E0F12] border-b border-white/[0.05]">
        <div className="mx-auto w-full max-w-[760px] h-[56px] px-3 flex items-center justify-between">
          <button
            type="button"
            aria-label="返回首页"
            data-testid="settings-back-btn"
            onClick={() => {
              platform.haptic('light');
              goProjectsHome();
            }}
            className="w-[42px] h-[42px] flex items-center justify-center rounded-full text-white active:bg-white/10"
          >
            <ChevronLeft className="w-6 h-6" strokeWidth={1.8} />
          </button>
          <h1 className="text-[16px] font-semibold text-white">设置与账号</h1>
          <div className="w-[42px]" />
        </div>
      </header>

      <div className="flex-1 overflow-y-auto pb-[max(32px,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-[760px] px-4 py-5 space-y-5">
          {/* Current Account Profile Card */}
          {user && (
            <section className="rounded-[22px] bg-[#16181D] border border-white/[0.07] p-5 space-y-4">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <h2 className="text-[18px] font-semibold text-white truncate">
                      {user.displayName || user.username}
                    </h2>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                        user.role === 'admin'
                          ? 'bg-[#FF8A65]/18 text-[#FF8A65]'
                          : 'bg-white/[0.08] text-[#C4C8D4]'
                      }`}
                    >
                      {user.role === 'admin' ? '管理员' : '成员'}
                    </span>
                  </div>
                  <p className="text-[13px] text-[#7E8594] mt-0.5">@{user.username}</p>
                </div>

                <button
                  type="button"
                  data-testid="settings-logout-btn"
                  onClick={() => void logout()}
                  className="h-[38px] px-3.5 rounded-full bg-[#24272F] text-[#F87171] text-[13px] font-medium flex items-center gap-1.5 active:bg-white/10 shrink-0"
                >
                  <LogOut className="w-4 h-4" />
                  <span>退出登录</span>
                </button>
              </div>

              {user.mustChangePassword && (
                <div className="rounded-xl bg-[#FBBF24]/12 border border-[#FBBF24]/30 px-3.5 py-2.5 flex items-center gap-2 text-[12px] text-[#FDE68A]">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>当前仍在使用系统初始密码，请在下方立即修改为您自己的密码。</span>
                </div>
              )}

              {/* Storage quota */}
              <div className="rounded-xl bg-[#0E0F12]/80 border border-white/[0.05] p-3.5 space-y-2">
                <div className="flex items-center justify-between text-[12px]">
                  <span className="text-[#A1A6B3] flex items-center gap-1.5">
                    <HardDrive className="w-3.5 h-3.5 text-[#FF8A65]" />
                    存储空间
                  </span>
                  <span className="text-[#E4E7EE] tabular-nums">
                    {formatStorage(user.usedBytes)} / {formatStorage(user.storageQuotaBytes)}
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      usedPct > 85 ? 'bg-[#F87171]' : 'bg-[#FF8A65]'
                    }`}
                    style={{ width: `${Math.max(2, usedPct)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] text-[#7E8594] tabular-nums">
                  <span>{user.projectCount} 个项目 · {user.taskCount} 张照片任务</span>
                  <span>{usedPct}%</span>
                </div>
              </div>
            </section>
          )}

          {/* Change Own Password Card */}
          <section className="rounded-[22px] bg-[#16181D] border border-white/[0.07] p-5 space-y-4">
            <div className="flex items-center gap-2">
              <KeyRound className="w-4 h-4 text-[#FF8A65]" />
              <h2 className="text-[15px] font-semibold text-white">修改当前账号密码</h2>
            </div>

            <form onSubmit={(e) => void handleChangeOwnPassword(e)} className="space-y-3">
              <input
                type="password"
                data-testid="self-pwd-current"
                autoComplete="current-password"
                placeholder="当前密码"
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
              />
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <input
                  type="password"
                  data-testid="self-pwd-new"
                  autoComplete="new-password"
                  placeholder="新密码（至少 8 位）"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
                />
                <input
                  type="password"
                  data-testid="self-pwd-confirm"
                  autoComplete="new-password"
                  placeholder="确认新密码"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
                />
              </div>
              <button
                type="submit"
                data-testid="self-pwd-submit"
                disabled={changingOwnPwd || !currentPassword || !newPassword || !confirmPassword}
                className="h-[44px] px-6 rounded-full bg-[#24272F] hover:bg-[#2E323D] text-white text-[14px] font-medium flex items-center justify-center gap-2 disabled:opacity-45"
              >
                {changingOwnPwd && <Loader2 className="w-4 h-4 animate-spin" />}
                <span>更新密码</span>
              </button>
            </form>
          </section>

          {/* Admin-only Account Management Section */}
          {isAdmin && (
            <section
              data-testid="admin-users-section"
              className="rounded-[22px] bg-[#16181D] border border-white/[0.07] p-5 space-y-4"
            >
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Shield className="w-4 h-4 text-[#FF8A65]" />
                  <div>
                    <h2 className="text-[15px] font-semibold text-white">账号管理（管理员）</h2>
                    <p className="text-[11px] text-[#7E8594]">
                      共 {users.length} 个账号 · 可创建、改密、停用或删除其他账号
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  data-testid="admin-create-user-btn"
                  onClick={() => setCreateOpen(true)}
                  className="h-[38px] px-4 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[13px] font-semibold flex items-center gap-1.5 active:opacity-90 shrink-0"
                >
                  <UserPlus className="w-4 h-4" />
                  <span>新建账号</span>
                </button>
              </div>

              {loadingUsers && users.length === 0 ? (
                <div className="py-10 flex items-center justify-center text-[#7E8594] gap-2">
                  <Loader2 className="w-5 h-5 animate-spin text-[#FF8A65]" />
                  <span className="text-[13px]">加载账号列表…</span>
                </div>
              ) : (
                <div className="space-y-2.5" data-testid="admin-user-list">
                  {users.map((u) => {
                    const isSelf = u.id === user?.id;
                    return (
                      <div
                        key={u.id}
                        data-testid={`admin-user-row-${u.username}`}
                        className="rounded-2xl bg-[#0E0F12]/80 border border-white/[0.06] p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                      >
                        <div className="min-w-0 space-y-1">
                          <div className="flex items-center gap-2 flex-wrap">
                            <span className="text-[14px] font-medium text-white truncate">
                              {u.displayName || u.username}
                            </span>
                            <span className="text-[12px] text-[#7E8594]">@{u.username}</span>
                            {u.role === 'admin' && (
                              <span className="px-1.5 py-0.5 rounded-md bg-[#FF8A65]/18 text-[#FF8A65] text-[10px] font-medium">
                                管理员
                              </span>
                            )}
                            {!u.isActive && (
                              <span className="px-1.5 py-0.5 rounded-md bg-[#F87171]/15 text-[#FCA5A5] text-[10px] font-medium">
                                已停用
                              </span>
                            )}
                            {isSelf && (
                              <span className="px-1.5 py-0.5 rounded-md bg-white/10 text-[#C4C8D4] text-[10px]">
                                当前
                              </span>
                            )}
                          </div>
                          <div className="text-[11px] text-[#7E8594] flex flex-wrap items-center gap-x-3 gap-y-0.5 tabular-nums">
                            <span>
                              {u.projectCount} 项目 · {u.taskCount} 任务
                            </span>
                            <span>
                              {formatStorage(u.usedBytes)} / {formatStorage(u.storageQuotaBytes)}
                            </span>
                            <span>最近登录：{formatDateTime(u.lastLoginAt)}</span>
                          </div>
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0 flex-wrap">
                          <button
                            type="button"
                            data-testid={`admin-reset-pwd-${u.username}`}
                            onClick={() => {
                              setResetTarget(u);
                              setResetPasswordVal('');
                            }}
                            className="h-[34px] px-3 rounded-full bg-[#1C1F26] border border-white/[0.07] text-[#E4E7EE] text-[12px] flex items-center gap-1 active:bg-white/10"
                          >
                            <KeyRound className="w-3.5 h-3.5" />
                            <span>改密</span>
                          </button>

                          {!isSelf && (
                            <>
                              <button
                                type="button"
                                data-testid={`admin-toggle-active-${u.username}`}
                                onClick={() => void handleToggleActive(u)}
                                className="h-[34px] px-3 rounded-full bg-[#1C1F26] border border-white/[0.07] text-[#C4C8D4] text-[12px] flex items-center gap-1 active:bg-white/10"
                              >
                                {u.isActive ? (
                                  <>
                                    <UserX className="w-3.5 h-3.5" />
                                    <span>停用</span>
                                  </>
                                ) : (
                                  <>
                                    <UserCheck className="w-3.5 h-3.5 text-[#34D399]" />
                                    <span className="text-[#34D399]">启用</span>
                                  </>
                                )}
                              </button>

                              <button
                                type="button"
                                data-testid={`admin-delete-user-${u.username}`}
                                onClick={() => setDeleteTarget(u)}
                                className="h-[34px] px-3 rounded-full bg-[#261B1D] border border-[#F87171]/25 text-[#F87171] text-[12px] flex items-center gap-1 active:bg-[#F87171]/20"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                                <span>删除</span>
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>
          )}
        </div>
      </div>

      {/* Create User BottomSheet */}
      <BottomSheet
        open={createOpen}
        title="新建账号"
        onClose={() => setCreateOpen(false)}
        testId="admin-create-user-sheet"
      >
        <form onSubmit={(e) => void handleCreateUser(e)} className="space-y-3.5 pb-2">
          <div>
            <label className="block text-[12px] text-[#A1A6B3] mb-1">
              用户名（3-32 位小写字母、数字、._-）
            </label>
            <input
              type="text"
              required
              data-testid="create-user-username"
              autoCapitalize="none"
              autoCorrect="off"
              placeholder="例如：alice"
              value={newUsername}
              onChange={(e) => setNewUsername(e.target.value)}
              className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
            />
          </div>

          <div>
            <label className="block text-[12px] text-[#A1A6B3] mb-1">显示名称（可选）</label>
            <input
              type="text"
              data-testid="create-user-display"
              placeholder="例如：摄影师小李"
              value={newDisplayName}
              onChange={(e) => setNewDisplayName(e.target.value)}
              className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
            />
          </div>

          <div>
            <label className="block text-[12px] text-[#A1A6B3] mb-1">初始密码（至少 8 位）</label>
            <input
              type="password"
              required
              data-testid="create-user-password"
              autoComplete="new-password"
              placeholder="请设置初始登录密码"
              value={newUserPassword}
              onChange={(e) => setNewUserPassword(e.target.value)}
              className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[12px] text-[#A1A6B3] mb-1">角色</label>
              <select
                data-testid="create-user-role"
                value={newUserRole}
                onChange={(e) => setNewUserRole(e.target.value as 'user' | 'admin')}
                className="w-full h-[44px] px-3 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white focus:outline-none focus:border-[#FF8A65]/70"
              >
                <option value="user">普通成员</option>
                <option value="admin">管理员</option>
              </select>
            </div>
            <div>
              <label className="block text-[12px] text-[#A1A6B3] mb-1">存储配额（MB）</label>
              <input
                type="number"
                min={64}
                max={102400}
                value={newUserQuotaMb}
                onChange={(e) => setNewUserQuotaMb(e.target.value)}
                className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white focus:outline-none focus:border-[#FF8A65]/70"
              />
            </div>
          </div>

          <button
            type="submit"
            data-testid="create-user-submit"
            disabled={creatingUser || !newUsername.trim() || newUserPassword.length < 8}
            className="w-full h-[48px] mt-1 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[15px] font-semibold flex items-center justify-center gap-2 disabled:opacity-50"
          >
            {creatingUser ? <Loader2 className="w-4 h-4 animate-spin" /> : <Users className="w-4 h-4" />}
            <span>{creatingUser ? '创建中…' : '确认创建账号'}</span>
          </button>
        </form>
      </BottomSheet>

      {/* Reset User Password BottomSheet */}
      <BottomSheet
        open={Boolean(resetTarget)}
        title={resetTarget ? `重置 ${resetTarget.username} 的密码` : '重置密码'}
        onClose={() => setResetTarget(null)}
        testId="admin-reset-pwd-sheet"
      >
        {resetTarget && (
          <form onSubmit={(e) => void handleResetUserPassword(e)} className="space-y-3.5 pb-2">
            <p className="text-[12px] text-[#8E94A3]">
              重置后，该账号当前在所有设备上的登录会话将立即失效，需要使用新密码重新登录。
            </p>
            <input
              type="password"
              required
              data-testid="admin-reset-pwd-input"
              autoComplete="new-password"
              placeholder="输入新密码（至少 8 位）"
              value={resetPasswordVal}
              onChange={(e) => setResetPasswordVal(e.target.value)}
              className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
            />
            <button
              type="submit"
              data-testid="admin-reset-pwd-confirm"
              disabled={resettingPwd || resetPasswordVal.length < 8}
              className="w-full h-[48px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[15px] font-semibold flex items-center justify-center gap-2 disabled:opacity-50"
            >
              {resettingPwd && <Loader2 className="w-4 h-4 animate-spin" />}
              <span>确认修改密码</span>
            </button>
          </form>
        )}
      </BottomSheet>

      {/* Delete User Confirmation BottomSheet */}
      <BottomSheet
        open={Boolean(deleteTarget)}
        title="永久删除账号"
        onClose={() => setDeleteTarget(null)}
        testId="admin-delete-user-sheet"
      >
        {deleteTarget && (
          <div className="space-y-4 pb-2">
            <div className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/30 p-3.5 text-[13px] text-[#FCA5A5] leading-relaxed">
              确定要永久删除账号 <strong className="text-white">@{deleteTarget.username}</strong> 吗？
              <br />
              该账号名下的全部 <strong className="text-white">{deleteTarget.projectCount}</strong>{' '}
              个项目、<strong className="text-white">{deleteTarget.taskCount}</strong>{' '}
              个图片任务以及磁盘原图和 AI 缓存文件将被彻底清除且无法恢复。
            </div>
            <div className="grid grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() => setDeleteTarget(null)}
                className="h-[46px] rounded-full bg-[#24272F] text-[#ECEEF2] text-[14px] font-medium"
              >
                取消
              </button>
              <button
                type="button"
                data-testid="admin-delete-user-confirm"
                disabled={deletingUser}
                onClick={() => void handleConfirmDeleteUser()}
                className="h-[46px] rounded-full bg-[#EF4444] text-white text-[14px] font-semibold flex items-center justify-center gap-2 disabled:opacity-50"
              >
                {deletingUser && <Loader2 className="w-4 h-4 animate-spin" />}
                <span>确认删除</span>
              </button>
            </div>
          </div>
        )}
      </BottomSheet>
    </div>
  );
};
