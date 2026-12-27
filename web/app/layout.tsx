import "./style.css";
export const metadata = { title: "CycleSight • Battery research" };
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
