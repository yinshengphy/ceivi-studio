import React, { useEffect } from 'react';
import { Keyboard, X } from 'lucide-react';

export interface ShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

interface ShortcutRow {
  keys: string[];
  desc: string;
}

interface ShortcutGroup {
  title: string;
  items: ShortcutRow[];
}

const SHORTCUT_GROUPS: ShortcutGroup[] = [
  {
    title: '编辑与历史',
    items: [
      { keys: ['Ctrl / ⌘', 'Z'], desc: '撤销上一步操作' },
      { keys: ['Ctrl / ⌘', 'Shift', 'Z'], desc: '重做操作' },
      { keys: ['\\'], desc: '按住瞬时对比原图（Before / After）' },
      { keys: ['双击滑块'], desc: '快速将该参数恢复默认值' },
    ],
  },
  {
    title: '画布工具切换',
    items: [
      { keys: ['V'], desc: '抓手 / 选择浏览模式' },
      { keys: ['Q'], desc: '手动液化画笔（推拉 / 膨胀 / 收缩）' },
      { keys: ['E'], desc: 'AI 智能消除笔（涂抹去除杂物路人）' },
      { keys: ['B'], desc: '局部擦回 / 恢复画笔（保护原生细节）' },
      { keys: ['W'], desc: '白平衡吸管（点击中性灰中和色偏）' },
      { keys: ['C'], desc: '自由与比例裁剪 / 旋转翻转' },
      { keys: ['['], desc: '减小画笔尺寸' },
      { keys: [']'], desc: '增大画笔尺寸' },
    ],
  },
  {
    title: '画布缩放与图库导航',
    items: [
      { keys: ['0'], desc: '缩放适应画布窗口' },
      { keys: ['1'], desc: '100% 原始像素视图' },
      { keys: ['←'], desc: '切换到上一张照片' },
      { keys: ['→'], desc: '切换到下一张照片' },
      { keys: ['?'], desc: '打开 / 关闭快捷键一览' },
      { keys: ['Esc'], desc: '退出当前弹窗或回到浏览模式' },
    ],
  },
];

export const ShortcutsModal: React.FC<ShortcutsModalProps> = ({ open, onClose }) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      onClick={onClose}
      data-testid="shortcuts-modal"
    >
      <div
        className="w-full max-w-[600px] rounded-xl bg-[#191B1F] border border-white/10 shadow-[0_24px_64px_rgba(0,0,0,0.75)] overflow-hidden flex flex-col max-h-[85vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-4 py-3 border-b border-white/[0.08] bg-[#1E2026]">
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded-md bg-[#F5A623]/15 border border-[#F5A623]/30 flex items-center justify-center text-[#F5A623]">
              <Keyboard className="w-3.5 h-3.5" />
            </div>
            <div>
              <h2 className="text-[13px] font-semibold text-[#ECEEF2]">快捷键一览</h2>
              <p className="text-[11px] text-[#7D8594]">曦微影像 · Ceivi Studio 高效暗室键盘操作</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭快捷键弹窗"
            className="p-1.5 rounded-md text-[#8D94A2] hover:text-white hover:bg-white/[0.08] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 overflow-y-auto grid grid-cols-1 gap-4">
          {SHORTCUT_GROUPS.map((group) => (
            <div key={group.title} className="flex flex-col gap-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#F5A623]/90">
                {group.title}
              </div>
              <div className="rounded-lg bg-[#14161A] border border-white/[0.06] divide-y divide-white/[0.05]">
                {group.items.map((item) => (
                  <div
                    key={item.desc}
                    className="flex items-center justify-between gap-3 px-3 py-2 text-[12px]"
                  >
                    <span className="text-[#C9CED8]">{item.desc}</span>
                    <div className="flex items-center gap-1 shrink-0">
                      {item.keys.map((k, idx) => (
                        <React.Fragment key={k}>
                          <kbd className="px-1.5 py-0.5 rounded bg-[#23262C] border border-white/15 text-[10.5px] font-mono text-[#ECEEF2] shadow-[0_1px_0_rgba(0,0,0,0.6)]">
                            {k}
                          </kbd>
                          {idx < item.keys.length - 1 && (
                            <span className="text-[10px] text-[#68707E]">+</span>
                          )}
                        </React.Fragment>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>

        <div className="flex items-center justify-between px-4 py-2.5 border-t border-white/[0.07] bg-[#16181C]">
          <span className="text-[11px] text-[#7D8594]">
            提示：滚轮可缩放画布，空格或抓手拖拽可平移视口
          </span>
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-1.5 rounded-md bg-[#262A32] hover:bg-[#313641] text-[12px] font-medium text-[#ECEEF2] transition-colors cursor-pointer"
          >
            知道了
          </button>
        </div>
      </div>
    </div>
  );
};

export default ShortcutsModal;
